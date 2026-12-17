import os
from typing import BinaryIO

import regex


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(
        split_special_token, bytes
    ), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def find_all_chunk_boundaries(
    file: BinaryIO,
    special_tokens: list[bytes],
    num_processes: int = 4,
) -> list[int]:
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    if not special_tokens:
        return [0, file_size]

    boundaries = []

    # iterate over tokens in parallel and find all chunk boundaries
    for token in special_tokens:
        boundaries.extend(find_chunk_boundaries(file, num_processes, token))
    return sorted(set(boundaries))


Vocab = dict[int, bytes]
Merge = tuple[bytes, bytes]


class BPETokenizer:
    def __init__(
        self,
        num_processes: int = 4,
        vocab: Vocab | None = None,
        merges: list[Merge] | None = None,
        special_tokens: list[str] | None = None,
    ):
        self.num_processes = num_processes
        self.vocab: Vocab = (
            vocab if vocab is not None else {i: bytes([i]) for i in range(256)}
        )
        self.pre_token_counts: dict[tuple[bytes, ...], int] = {}
        self.merges: list[Merge] = list(merges or [])
        self.special_tokens = list(special_tokens or [])
        self._refresh_encode_state()

    def _refresh_encode_state(self):
        self.token_to_id = {token: token_id for token_id, token in self.vocab.items()}
        self.merge_ranks = {merge: rank for rank, merge in enumerate(self.merges)}
        self._pretoken_pattern = regex.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )
        special_pattern = "|".join(
            regex.escape(token)
            for token in sorted(self.special_tokens, key=len, reverse=True)
        )
        self._special_pattern = (
            regex.compile(special_pattern) if special_pattern else None
        )

    def _encode_pretoken(self, token: str) -> list[int]:
        pieces = [bytes([byte]) for byte in token.encode("utf-8")]
        while len(pieces) > 1:
            best_pair = None
            best_rank = None
            for pair in zip(pieces, pieces[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair, best_rank = pair, rank
            if best_pair is None:
                break

            merged = []
            i = 0
            while i < len(pieces):
                if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == best_pair:
                    merged.append(pieces[i] + pieces[i + 1])
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        return [self.token_to_id[piece] for piece in pieces]

    def _encode_text_piece(self, text: str) -> list[int]:
        ids = []
        for token in self._pretoken_pattern.findall(text):
            ids.extend(self._encode_pretoken(token))
        return ids

    def encode(self, text: str) -> list[int]:
        if self._special_pattern is None:
            return self._encode_text_piece(text)

        ids = []
        cursor = 0
        for match in self._special_pattern.finditer(text):
            ids.extend(self._encode_text_piece(text[cursor : match.start()]))
            ids.append(self.token_to_id[match.group().encode("utf-8")])
            cursor = match.end()
        ids.extend(self._encode_text_piece(text[cursor:]))
        return ids

    def encode_iterable(self, iterable):
        """Encode a stream of text while retaining only a small overlap buffer."""
        buffer = ""
        for text in iterable:
            buffer += text
            if len(buffer) <= 8192:
                continue

            # Keep enough trailing text for a pre-token and any special token
            # to finish across the next input boundary.
            limit = len(buffer) - 4096
            matches = list(self._pretoken_pattern.finditer(buffer[:limit]))
            if not matches:
                continue
            cut = matches[-1].end()

            if self._special_pattern is not None:
                special_matches = list(self._special_pattern.finditer(buffer[:limit]))
                if special_matches and special_matches[-1].end() > cut:
                    cut = special_matches[-1].start()
            if cut <= 0:
                continue

            yield from self.encode(buffer[:cut])
            buffer = buffer[cut:]

        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[token_id] for token_id in ids).decode(
            "utf-8", errors="replace"
        )

    def get_chunk_pre_token_counts(self, input_str: str):
        pat = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        if self.special_tokens:
            special_pattern = "|".join(
                regex.escape(token)
                for token in sorted(self.special_tokens, key=len, reverse=True)
            )
            pieces = regex.split(special_pattern, input_str)
        else:
            pieces = [input_str]

        for piece in pieces:
            for token in regex.findall(pat, piece):
                token_bytes = tuple(bytes([byte]) for byte in token.encode("utf-8"))
                self.pre_token_counts[token_bytes] = (
                    self.pre_token_counts.get(token_bytes, 0) + 1
                )

    def get_tokens_from_pre_token(
        self, pre_token: tuple[bytes, ...]
    ) -> dict[Merge, int]:
        pair_counts: dict[Merge, int] = {}
        for i in range(len(pre_token) - 1):
            pair = (pre_token[i], pre_token[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        return pair_counts

    def update_pre_token_counts_with_merge(self, merge: Merge):
        new_pre_token_counts: dict[tuple[bytes, ...], int] = {}
        for pre_token, count in self.pre_token_counts.items():
            new_pre_token = []
            i = 0
            while i < len(pre_token):
                if i < len(pre_token) - 1 and (pre_token[i], pre_token[i + 1]) == merge:
                    new_pre_token.append(pre_token[i] + pre_token[i + 1])
                    i += 2
                else:
                    new_pre_token.append(pre_token[i])
                    i += 1
            key = tuple(new_pre_token)
            new_pre_token_counts[key] = new_pre_token_counts.get(key, 0) + count
        self.pre_token_counts = new_pre_token_counts

    def find_merge(self) -> Merge | None:
        if not self.pre_token_counts:
            return None

        pair_counts: dict[Merge, int] = {}
        for pre_token, pre_token_count in self.pre_token_counts.items():
            pair_counts_in_token = self.get_tokens_from_pre_token(pre_token)
            for pair, count in pair_counts_in_token.items():
                pair_counts[pair] = pair_counts.get(pair, 0) + count * pre_token_count

        merge = max(
            pair_counts, key=lambda pair: (pair_counts[pair], pair), default=None
        )
        if merge:
            self.merges.append(merge)
            # update vocab with the new merge
            self.vocab[len(self.vocab)] = merge[0] + merge[1]
            # uupdate pre_token_counts keys with the merge
            self.update_pre_token_counts_with_merge(merge)

        return merge

    def train(
        self,
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
    ) -> tuple[Vocab, list[Merge]]:

        for token in special_tokens:
            self.vocab[len(self.vocab)] = token.encode("utf-8")
        self.special_tokens = special_tokens
        self._refresh_encode_state()

        with open(input_path, "rb") as f:
            boundaries = find_all_chunk_boundaries(
                file=f,
                special_tokens=[t.encode("utf-8") for t in special_tokens],
                num_processes=self.num_processes,
            )

            for i in range(len(boundaries) - 1):
                start, end = boundaries[i], boundaries[i + 1]
                f.seek(start)
                chunk = f.read(end - start).decode("utf-8", errors="ignore")
                # Run pre-tokenization on your chunk and store the counts for each pre-token
                self.get_chunk_pre_token_counts(chunk)

            while len(self.vocab) < vocab_size:
                merge = self.find_merge()
                if not merge:
                    break
            self._refresh_encode_state()

        return self.vocab, self.merges
