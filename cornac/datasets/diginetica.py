# Copyright 2026 The Cornac Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
Diginetica dataset is originally from the CIKM 2016 competition.

Each user's sessions are ordered by day, since the timestamps hold the day and the
position in the session: the second-to-last session is the validation session, the
last one is the test session, and the rest are training sessions.
"""

from typing import List

from ..data import Reader
from ..utils import cache


def load_train(fmt="USIT", reader: Reader = None) -> List:
    """Load train data

    Parameters
    ----------
    reader: `obj:cornac.data.Reader`, default: None
        Reader object used to read the data.

    Returns
    -------
    data: array-like
        Data in the form of a list of tuples (user, session, item, timestamp).
    """
    fpath = cache(
        url="https://static.preferred.ai/cornac/datasets/diginetica/v2/train.zip",
        unzip=True,
        relative_path="diginetica/v2/train.csv",
    )
    reader = Reader() if reader is None else reader
    return reader.read(fpath, fmt=fmt, sep=",")


def load_val(fmt="USIT", reader: Reader = None, mode="session-based") -> List:
    """Load validation data

    Parameters
    ----------
    reader: `obj:cornac.data.Reader`, default: None
        Reader object used to read the data.

    mode: str, default: 'session-based'
        - ``'session-based'`` (default): each user's validation session.
        - ``'session-aware'``: the training sessions followed by the validation
          sessions, so a session-aware model can use each user's earlier
          sessions.

    Returns
    -------
    data: array-like
        Data in the form of a list of tuples (user, session, item, timestamp).
    """
    if mode not in ("session-based", "session-aware"):
        raise ValueError(f"mode='{mode}' not supported; choose 'session-based' or 'session-aware'")
    fpath = cache(
        url="https://static.preferred.ai/cornac/datasets/diginetica/v2/val.zip",
        unzip=True,
        relative_path="diginetica/v2/val.csv",
    )
    reader = Reader() if reader is None else reader
    data = reader.read(fpath, fmt=fmt, sep=",")
    if mode == "session-aware":
        data = load_train(fmt=fmt, reader=reader) + data
    return data


def load_test(fmt="USIT", reader: Reader = None, mode="session-based") -> List:
    """Load test data

    Parameters
    ----------
    reader: `obj:cornac.data.Reader`, default: None
        Reader object used to read the data.

    mode: str, default: 'session-based'
        - ``'session-based'`` (default): each user's test session.
        - ``'session-aware'``: the training sessions followed by the test
          sessions, so a session-aware model can use each user's earlier
          sessions.

    Returns
    -------
    data: array-like
        Data in the form of a list of tuples (user, session, item, timestamp).
    """
    if mode not in ("session-based", "session-aware"):
        raise ValueError(f"mode='{mode}' not supported; choose 'session-based' or 'session-aware'")
    fpath = cache(
        url="https://static.preferred.ai/cornac/datasets/diginetica/v2/test.zip",
        unzip=True,
        relative_path="diginetica/v2/test.csv",
    )
    reader = Reader() if reader is None else reader
    data = reader.read(fpath, fmt=fmt, sep=",")
    if mode == "session-aware":
        data = load_train(fmt=fmt, reader=reader) + data
    return data
