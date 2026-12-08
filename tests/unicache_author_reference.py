"""Independent test oracle compiled from the pinned author's own Python AST.

This imports no author vLLM fork and changes no policy/statistics body. It is
kept separate from the runtime port so copied formulas cannot be their own
correctness oracle. All clock/hit inputs in tests are explicitly supplied.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections import deque
from enum import Enum
from functools import lru_cache
import hashlib
import heapq
import logging
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Dict, List, Tuple, Union

import numpy as np


AUTHOR = Path(
    os.environ.get(
        "UNICACHE_AUTHOR_SOURCE",
        str(Path(__file__).resolve().parents[1] / "baselines" / "unicache" / "vendor" / "UniCache"),
    )
)
SOURCE_HASHES = {
    "vllm/core/evictor.py":"9a57aa362e1bb30a9bbd7063a08c85dd0cdb0bf04acd6382b7071ae251304bc3",
    "vllm/simulator/hybrid_utils.py":"438605bbcfcf7fcd62f53e3b7c4ec902b1367ad8cf50915cad9943c18f49e38c",
    "vllm/simulator/output_simulator.py":"a5dadab71c555f66a73969c4603374b75edde8d52da8f31adb667016c1ebddf9",
}
NAMES = {"Evictor","_cached_lognorm_params","_cached_lognorm_cdf","TASK_CONFIG",
         "_INV_HALF_LIFE","_PRECOMPUTED_DECAY","SimpleHYBRIDlockMetaData","SimpleHYBRIDEvictor"}


def source_tree(relative):
    data = (AUTHOR/relative).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SOURCE_HASHES[relative]
    return ast.parse(data.decode(),filename=str(AUTHOR/relative))


def named(node):
    if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
        return node.name
    if isinstance(node,ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0],ast.Name):
        return node.targets[0].id


def compile_nodes(nodes,namespace):
    tree = ast.Module(body=nodes,type_ignores=[])
    ast.fix_missing_locations(tree)
    exec(compile(tree,"<unmodified-official-unicache-oracle>","exec"),namespace)


class Oracle:
    def __init__(self,clock):
        enum_namespace = {"__name__":__name__,"Enum":Enum}
        compile_nodes([node for node in source_tree("vllm/simulator/hybrid_utils.py").body
                       if named(node) == "TaskType"],enum_namespace)
        self.TaskType = enum_namespace["TaskType"]
        output = next(node for node in source_tree("vllm/simulator/output_simulator.py").body
                      if named(node) == "OutputSimulator")
        methods = [node for node in output.body if named(node) in {"update_hit_rates","parser_conv_key"}]
        assert len(methods) == 2
        namespace = {"__name__":__name__,"logger":logging.getLogger(__name__)}
        host = ast.ClassDef(name="AuthorStatistics",bases=[],keywords=[],body=methods,decorator_list=[])
        compile_nodes([host],namespace)
        self.stats = namespace["AuthorStatistics"]()
        queues = ["single","text","file","image","search","agentic"]
        self.stats.tracked_hit_stats = {q:deque(maxlen=500) for q in queues}
        self.stats.step_track = self.stats.global_hit_tokens_num = self.stats.global_tokens = 0
        self.stats.request_id_2_hit_rate_map = {}
        self.stats.request_id_2_hit_count_map = {}
        self.stats.request_id_2_conv_key_map = {}
        self.stats.DECAY_QUEUES = queues
        namespace = dict(__name__=__name__,ABC=ABC,abstractmethod=abstractmethod,
            Dict=Dict,List=List,Tuple=Tuple,Union=Union,deque=deque,lru_cache=lru_cache,
            heapq=heapq,math=math,os=os,random=random,np=np,logger=logging.getLogger(__name__),
            TaskType=self.TaskType,time=SimpleNamespace(time=clock),
            GLOBAL_SIMULATOR_CONFIG=SimpleNamespace(simulator_enable_virtual_time=False,
                eviction_policy="SimpleHYBRID"),
            GLOBAL_TIMER=SimpleNamespace(get_current_time=clock),
            get_global_output_simulator=lambda:self.stats)
        nodes = [node for node in source_tree("vllm/core/evictor.py").body if named(node) in NAMES]
        assert {named(node) for node in nodes} == NAMES
        compile_nodes(nodes,namespace)
        self.policy = namespace["SimpleHYBRIDEvictor"]()
        self.Metadata = namespace["SimpleHYBRIDlockMetaData"]
        self.namespace = namespace
        assert not self.policy.enable_hybrid_opt

    def record_hit(self,rid,task_type,hit,prompt):
        task = self.TaskType(task_type)
        prefix = {
            self.TaskType.MULTI_TURN_TEXT:"text_ShareGPT-multi-turn_reference",
            self.TaskType.MULTI_TURN_FILE:"file_ShareGPT-multi-turn_reference",
            self.TaskType.MULTI_TURN_IMAGE:"image_ShareGPT-multi-turn_reference",
            self.TaskType.MULTI_TURN_SEARCH:"search_ShareGPT-multi-turn_reference",
            self.TaskType.MULTI_TURN_AGENTIC:"alfred_reference",
            self.TaskType.SINGLE_TURN:"single_reference",
            self.TaskType.SINGLE_TURN_RANDOM:"apps_reference",
        }[task]
        self.stats.request_id_2_conv_key_map[str(rid)] = f"id_{prefix}_{rid}_turn_0"
        self.stats.update_hit_rates(str(rid),hit,prompt)


def metadata_record(metadata):
    return {name:getattr(metadata,name) for name in (
        "content_hash","num_hashed_tokens","last_accessed","access_count","task_type","is_decode")}
