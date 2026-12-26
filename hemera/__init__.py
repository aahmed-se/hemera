"""Hemera. A compact training engine implemented in Blood."""
import sys
if sys.version_info < (3, 15):
    raise ImportError("Hemera requires Python 3.15 or newer")

from .dtypes import DType, float32, float16, bfloat16, int32, int64, uint8, bool_ as bool
from .devices import Device, DeviceError, DeviceTensor, require_same_device, upload
from .shapes import Shape, ShapeError, check_shapes
from .tensor import (Tensor, tensor, from_buffer, from_numpy, ones, zeros, randn, backend, get_backend,
                     available_backends, manual_seed, no_grad, autocast)
from .quantization import QuantizedWeight, quantize
from . import autograd, nn, optim, metal, distributed, webgpu, rdma, profiler
from . import models
from .hf_tokenizer import HFTokenizer
from .models import from_pretrained, from_gguf, plan_pretrained
from .gguf import GGUFFile, GGUFTensor
from .mesh import DeviceMesh, DistributedTensor
from .weights import MappedWeights
from .parallel import ParallelLM, tensor_parallel
from .inference import BatchStats, DecodeChunk, DecodeState, ContinuousBatcher, PagedKVCache, TokenEvent
from .speculative import SpeculativeDecoder, SpeculativeStats
from .resident import ResidentLM
from .sharded import ShardedLM, plan_shards
from .tensor_parallel_lm import TensorParallelLM
from ._tensor_layout import plan_tensor_parallel
from ._pipeline import PipelineResult
from .tuning import tune_shards
from .storage import profile_storage, clear_workspace
from .dlpack import from_dlpack
from .autograd import gradcheck
from .data import TensorDataset, DataLoader
from .text import ByteTokenizer, ByteCorpus
from .bpe import BPETokenizer
from . import arrow
from .streaming import StreamingDataset
from .tokens import TokenDataset, prepare_tokens
from .safetensors import load_safetensors, save_safetensors, safetensors_metadata
from .checkpoint import save, load, save_checkpoint, load_checkpoint
from ._sharded_checkpoint import save_sharded_checkpoint, load_sharded_checkpoint
from .amp import GradScaler
from .trainer import Trainer, LRSchedule
from .resident_trainer import ResidentTrainer
from .planning import Hardware, TrainingPlan, plan
from .streams import Stream, StreamTensor, StreamStats, Event, PackedProjection

from .compiler import compile, GraphCompiler, CompileStats, CompiledFunction
from .experts import ExpertParallel, ExpertStats

__version__ = "0.59.0.dev0"
int4, int8 = "int4", "int8"
__all__ = ["int4", "int8", "models", "GGUFFile", "GGUFTensor", "from_gguf", "plan_pretrained", "HFTokenizer", "from_pretrained", "DeviceMesh", "DistributedTensor", "MappedWeights", "ParallelLM", "tensor_parallel", "SpeculativeDecoder", "SpeculativeStats", "ResidentLM", "ShardedLM", "plan_shards", "TensorParallelLM", "plan_tensor_parallel", "tune_shards", "PipelineResult",
           "compile", "GraphCompiler", "CompileStats", "CompiledFunction",
           "ExpertParallel", "ExpertStats", "BatchStats", "DecodeChunk", "DecodeState", "ContinuousBatcher", "PagedKVCache", "TokenEvent",
           "quantize", "QuantizedWeight", "profiler", "rdma", "load_safetensors", "save_safetensors", "safetensors_metadata",
           "DType", "float32", "float16", "bfloat16", "int32", "int64", "uint8", "bool",
           "from_buffer", "from_numpy", "from_dlpack", "profile_storage", "clear_workspace", "Tensor", "Shape", "ShapeError", "check_shapes", "tensor", "ones", "zeros", "randn", "backend", "get_backend",
           "available_backends", "manual_seed", "no_grad", "autocast", "autograd", "gradcheck", "nn", "optim", "metal", "distributed", "webgpu",
           "BPETokenizer", "arrow", "StreamingDataset", "TokenDataset", "prepare_tokens", "ByteTokenizer", "ByteCorpus", "TensorDataset", "DataLoader", "save", "load", "save_checkpoint", "load_checkpoint", "save_sharded_checkpoint", "load_sharded_checkpoint",
           "GradScaler", "Trainer", "ResidentTrainer", "LRSchedule", "Hardware", "TrainingPlan", "plan",
           "Device", "DeviceError", "DeviceTensor", "require_same_device", "upload",
           "Stream", "StreamTensor", "StreamStats", "Event", "PackedProjection"]
