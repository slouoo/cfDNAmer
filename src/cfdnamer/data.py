import random

import numpy as np
import orjson
import torch
from torch.utils.data import IterableDataset


class JsonlStreamDataset(IterableDataset):
    def __init__(self, file_path, config, is_training=True, buffer_size=20000):
        super().__init__()
        self.file_path = file_path
        self.config = config
        self.is_training = is_training
        self.buffer_size = buffer_size
        self.vocab = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}

    def _parse_chrom(self, chrom_str):
        chrom_str = str(chrom_str).replace("chr", "").upper()
        if chrom_str == "X":
            return 23
        if chrom_str == "Y":
            return 24
        try:
            return int(chrom_str)
        except Exception:
            return 0

    def _parse_line(self, line):
        try:
            data = orjson.loads(line)
            seq_str = data.get("seq", "")
            if not seq_str:
                return None

            seq_len = len(seq_str)
            target_len = self.config.max_seq_len
            real_len = min(seq_len, target_len)

            start_pos = int(data.get("pos", 0))
            chrom_id = self._parse_chrom(data.get("chrom", "1"))

            if seq_len > target_len:
                seq_str = seq_str[:target_len]

            input_ids = [self.vocab.get(base, 4) for base in seq_str]
            input_ids += [5] * (target_len - len(input_ids))

            meth_val = np.zeros(target_len, dtype=np.float32)
            meth_ind = np.zeros(target_len, dtype=np.int64)
            meth_cov = np.zeros(target_len, dtype=np.int64)

            meth_pos = data.get("meth_pos", [])
            meth_values = data.get("meth_val", [])
            meth_covs = data.get("meth_cov", [])

            if meth_covs:
                meth_iter = zip(meth_pos, meth_values, meth_covs)
            else:
                meth_iter = zip(meth_pos, meth_values, [1] * len(meth_pos))

            for pos, value, cov in meth_iter:
                if pos < target_len:
                    meth_ind[pos] = 1
                    meth_val[pos] = float(value)
                    meth_cov[pos] = int(cov)

            frag_len = min(data.get("frag_len", 0), self.config.max_frag_len)

            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "meth_val": torch.tensor(meth_val, dtype=torch.float32),
                "meth_ind": torch.tensor(meth_ind, dtype=torch.long),
                "meth_cov": torch.tensor(meth_cov, dtype=torch.long),
                "frag_len": torch.tensor(frag_len, dtype=torch.long),
                "real_len": torch.tensor(real_len, dtype=torch.long),
                "start_pos": torch.tensor(start_pos, dtype=torch.long),
                "chrom_id": torch.tensor(chrom_id, dtype=torch.long),
            }
        except Exception:
            return None

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1

        buffer = []
        try:
            with open(self.file_path, "r", encoding="utf-8") as handle:
                for i, line in enumerate(handle):
                    if i % num_workers == worker_id:
                        sample = self._parse_line(line)
                        if sample:
                            if self.is_training:
                                if len(buffer) < self.buffer_size:
                                    buffer.append(sample)
                                else:
                                    idx = random.randint(0, len(buffer) - 1)
                                    yield buffer[idx]
                                    buffer[idx] = sample
                            else:
                                yield sample
        except FileNotFoundError:
            pass

        if self.is_training:
            random.shuffle(buffer)
            for item in buffer:
                yield item

