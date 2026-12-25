
from ast import Tuple
import os
from collections.abc import Iterable, Iterator

from _pytest.warning_types import PytestUnhandledThreadExceptionWarning
from jaxtyping import Key
from pytest import Parser
from cs336_basics.pretokenization_example import find_chunk_boundaries
import regex as re
from collections import Counter
from multiprocessing import Pool
from argparse import ArgumentParser
import pickle

from tests.conftest import vocab_size

class Tokenizer:

    def __init__(self, vocab, merges, special_tokens=None):
        vocab: dict[int, bytes]  
        merges: list[tuple[bytes, bytes]]  
        
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []

        if self.special_tokens:
            self.special_tokens = sorted(self.special_tokens, key= lambda x: -len(x))

        self.reverse_vocab = {}

        for k, v in vocab.items():
            self.reverse_vocab[v] = k

        for token in self.special_tokens:
            if token.encode() not in self.reverse_vocab:
                self.vocab[len(self.vocab)] = token.encode()
                self.reverse_vocab[token.encode()] = len(self.vocab) - 1

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        vocab_filepath: str
        merges_filepath: str

        f_vocab = open(vocab_filepath,'rb')
        vocab = pickle.load(f_vocab)

        f_merges = open(merges_filepath, 'rb')
        merges = pickle.load(f_merges)
        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:

        if self.special_tokens:
            pattern = "(" + "|".join(re.escape(token) for token in self.special_tokens) + ")"
            chunk =  re.split(pattern, text)
        else:
            chunk = [text]

        
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        pretokenized = []

        for elem in chunk:

            if elem in self.special_tokens:
                pretokenized += [elem]
            else:
                pretokenized += re.findall(PAT, elem)
        
        id_list = []
        for pretoken in pretokenized:

            if self.special_tokens and pretoken in self.special_tokens:
                id_list.append(self.reverse_vocab[pretoken.encode()])
            else:

                word = [bytes([b]) for b in pretoken.encode()]

                for pair in self.merges:
                    
                    new_word = []
                    i = 0
                    while i < len(word):

                        if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                            new_word.append(word[i] + word[i+1])
                            i += 2
                        else:
                            new_word.append(word[i])
                            i += 1
                    
                    word = new_word

                for token in word:
                    id_list.append(self.reverse_vocab[token])
        
        return id_list


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:

        for text in iterable:
            for id in self.encode(text):
                yield id




    def decode(self, ids: list[int]) -> str:

        bytes = []

        for id in ids:
            bytes.append(self.vocab[id])
        
        bytes = b"".join(bytes)
        return bytes.decode(errors="replace")
        
