"""Append the checkpoint's MTP draft layer to a Qwen4-35B-A3B artifact as the `mtp/` companion.

The base artifact's payloads are copied unchanged to a distinct output file. The MTP tensors are
encoded with the trunk's rules: FP8 row RTN for projections, stored-scale MSE NVFP4 for the 256
routed experts, exact BF16 words for norms and controls. `--mtp-model` is a directory with a
`model.safetensors.index.json`, or one safetensors file, holding the checkpoint's `mtp.*` tensors.

    python3 -m tools.convert.qwen4_35b_a3b.mtp --base-artifact BASE.ninfer \\
      --mtp-model $MODELS/qwen4-35b-a3b-bf16 --out OUT.ninfer

`--delta-out DIR` writes only the new head and tail of the output (see `write_delta`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import (
    MAGIC,
    PAYLOAD_ALIGNMENT,
    PREFIX,
    PREFIX_BYTES,
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ObjectSpec,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
    encode_directory,
    parse_directory,
    plan_objects,
)
from tools.artifact.layouts import align_up, encode_direct, encode_expert_tiles_record
from tools.convert.common.safetensors import ShardReader

from .inventory import (
    E2M1,
    EXPERTS,
    FP8_TRANSFORMS,
    HIDDEN,
    INTERMEDIATE,
    MODEL_ID,
    MTP_MATRIX_SCALES,
    MTP_PREFIX,
    MTP_ROUTED_RECORDS,
    WEIGHTS_ID,
    ObjectPlan,
    build_mtp_inventory,
)
from .materialize import encode_fp8_payload, encode_payload, load_sources, materialize
from .rtn import DOWN, GATE_UP, EncodedExperts, nvfp4_mse_bank, read_expert_bank

_THREADS = 8
_EXPERT_SOURCES = tuple(f"mtp.layers.0.{name}" for name in (GATE_UP, DOWN))


def _specs(identity: ArtifactIdentity, objects) -> tuple[ObjectSpec, ...]:
    if identity != ArtifactIdentity(MODEL_ID, WEIGHTS_ID):
        raise ValueError(f"the base must be {MODEL_ID}/{WEIGHTS_ID}")
    if any(obj.name.startswith(MTP_PREFIX + "/") for obj in objects):
        raise ValueError("the base already contains MTP objects (complete or partial)")
    specs = tuple(
        ResourceSpec(obj.name, obj.encoding, obj.bytes)
        if isinstance(obj, ResourceObject)
        else TensorSpec(obj.name, obj.shape, obj.format, obj.layout)
        for obj in objects
    )
    if tuple(objects) != plan_objects(specs):
        raise ValueError("the base artifact's directory is not canonical")
    return specs


def _open_reader(model: Path) -> ShardReader:
    return ShardReader.from_file(model) if model.is_file() else ShardReader(model)


def source_names(plans: tuple[ObjectPlan, ...]) -> tuple[str, ...]:
    return tuple(name for plan in plans for name in plan.sources) + _EXPERT_SOURCES


def _preflight(plans: tuple[ObjectPlan, ...], reader: ShardReader) -> None:
    missing = sorted(set(source_names(plans)) - set(reader.names))
    if missing:
        raise ValueError(f"MTP checkpoint tensors are missing: {missing}")
    for plan in plans:
        if plan.sources:
            load_sources(plan, reader)  # dtype and shape


def _encode_experts(reader: ShardReader) -> EncodedExperts:
    gate_up = read_expert_bank(reader, _EXPERT_SOURCES[0], (EXPERTS, 2 * INTERMEDIATE, HIDDEN))
    down = read_expert_bank(reader, _EXPERT_SOURCES[1], (EXPERTS, HIDDEN, INTERMEDIATE))
    return EncodedExperts(*nvfp4_mse_bank(gate_up), *nvfp4_mse_bank(down))


def _chunks(data: memoryview):
    for start in range(0, len(data), 16 << 20):
        yield data[start : start + (16 << 20)]


def _digest(payload: object) -> str:
    digest = hashlib.sha256()
    for chunk in [payload] if isinstance(payload, (bytes, bytearray, memoryview)) else payload:
        digest.update(chunk)
    return digest.hexdigest()


def _encode(plans: tuple[ObjectPlan, ...], reader: ShardReader):
    """Yield `(name, payload)` for every MTP object, in inventory order."""

    experts = _encode_experts(reader)
    print("routed experts encoded", flush=True)
    scale_words = np.zeros((1, EXPERTS, 3), dtype=np.uint32)
    for plan in plans:
        name = plan.spec.name
        assert isinstance(plan.spec, TensorSpec)
        if name == MTP_ROUTED_RECORDS:
            records = []
            for expert in range(EXPERTS):
                scale_words[0, expert] = experts.scale_words(expert)
                record = encode_expert_tiles_record(
                    experts.words(expert), E2M1, HIDDEN, INTERMEDIATE
                )
                records.append(memoryview(record.numpy()))
            payload: object = records
        elif name == MTP_MATRIX_SCALES:
            payload = encode_direct(torch.from_numpy(scale_words.view(np.float32).copy()), "FP32")
        elif plan.transform in FP8_TRANSFORMS:
            payload = encode_fp8_payload(plan, reader)
        else:
            payload = encode_payload(plan.spec, materialize(plan, reader))
        yield name, payload


_ENCODERS = {
    "fp8": "FP8 row RTN with BF16-rounded multipliers widened to FP32",
    "routed_experts": "stored-scale MSE NVFP4 (column-order FP64 error sums)",
}


def append(base: Path, model: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    plans = build_mtp_inventory()
    digests: dict[str, str] = {}
    with Artifact.open(base) as source, _open_reader(model) as reader:
        base_specs = _specs(source.identity, source.objects)
        _preflight(plans, reader)
        specs = base_specs + tuple(plan.spec for plan in plans)
        output.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(output, source.identity, specs) as writer:
            for obj in source.objects:
                with source.payload(obj) as data:
                    writer.write(obj.name, _chunks(data))
            for name, payload in _encode(plans, reader):
                digests[name] = _digest(payload)
                writer.write(name, payload)
                print(name, flush=True)
    report = validate(base, output, digests)
    report.update(
        {
            "base": str(base.resolve()),
            "mtp_model": str(model.resolve()),
            "encoders": _ENCODERS,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        }
    )
    receipt = Path(str(output) + ".mtp.json")
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    return receipt


def validate(base: Path, output: Path, digests: dict[str, str]) -> dict[str, object]:
    """Re-read the output: base payloads equal the base's, MTP payloads equal what was encoded."""

    plans = build_mtp_inventory()
    with Artifact.open(base) as source, Artifact.open(output) as bundle:
        base_specs = _specs(source.identity, source.objects)
        expected = plan_objects(base_specs + tuple(plan.spec for plan in plans))
        if bundle.identity != source.identity or bundle.objects != expected:
            raise ValueError("the output directory is not the base plus the MTP inventory")
        for obj in source.objects:
            with source.payload(obj) as left, bundle.payload(obj.name) as right:
                if left != right:
                    raise ValueError(f"{obj.name}: base payload changed")
        for plan in plans:
            with bundle.payload(plan.spec.name) as data:
                if _digest(_chunks(data)) != digests[plan.spec.name]:
                    raise ValueError(f"{plan.spec.name}: stored payload differs from the encoding")
        return {
            "base_objects": len(base_specs),
            "mtp_objects": len(plans),
            "mtp_payload_bytes": sum(bundle.find(plan.spec.name).bytes for plan in plans),
            "mtp_sha256": digests,
        }


def write_delta(base_header: Path, model: Path, out_dir: Path) -> Path:
    """Write the output artifact as two parts around the base's unchanged payload region.

    `base_header` is the base artifact or any prefix of it that holds the whole directory. The
    output artifact is `head.bin`, then the base file from its payload offset to its end, then
    `tail.bin`; `delta.json` records the offsets, sizes and digests. This lets the base stay on
    another machine: object offsets are payload-relative, so the base payloads do not move.
    """

    out_dir.mkdir(parents=True, exist_ok=False)
    plans = build_mtp_inventory()
    with base_header.open("rb") as file:
        magic, json_bytes = PREFIX.unpack(file.read(PREFIX_BYTES))
        if magic != MAGIC:
            raise ValueError("the base is not an NInfer v2 artifact")
        directory = file.read(json_bytes)
        if len(directory) != json_bytes:
            raise ValueError("the base prefix is shorter than its directory")
    identity, objects = parse_directory(directory)
    base_specs = _specs(identity, objects)
    base_payload_offset = align_up(PREFIX_BYTES + json_bytes, PAYLOAD_ALIGNMENT)
    base_payload_bytes = objects[-1].offset + objects[-1].bytes
    planned = plan_objects(base_specs + tuple(plan.spec for plan in plans))
    new_directory = encode_directory(identity, planned)
    payload_offset = align_up(PREFIX_BYTES + len(new_directory), PAYLOAD_ALIGNMENT)
    head = PREFIX.pack(MAGIC, len(new_directory)) + new_directory
    head += b"\x00" * (payload_offset - len(head))
    (out_dir / "head.bin").write_bytes(head)
    digest = hashlib.sha256()
    cursor = base_payload_bytes
    with _open_reader(model) as reader, (out_dir / "tail.bin").open("xb") as tail:
        _preflight(plans, reader)
        by_name = {obj.name: obj for obj in planned}
        for name, payload in _encode(plans, reader):
            obj = by_name[name]
            chunks = [b"\x00" * (obj.offset - cursor)]
            chunks += [payload] if isinstance(payload, (bytes, bytearray, memoryview)) else payload
            written = -(obj.offset - cursor)
            for chunk in chunks:
                tail.write(chunk)
                digest.update(chunk)
                written += len(chunk)
            if written != obj.bytes:
                raise ValueError(f"{name}: encoded {written} bytes, planned {obj.bytes}")
            cursor = obj.offset + obj.bytes
            print(name, flush=True)
    report = {
        "base_payload_offset": base_payload_offset,
        "base_payload_bytes": base_payload_bytes,
        "base_file_bytes": base_payload_offset + base_payload_bytes,
        "head_bytes": len(head),
        "head_sha256": hashlib.sha256(head).hexdigest(),
        "tail_bytes": cursor - base_payload_bytes,
        "tail_sha256": digest.hexdigest(),
        "output_file_bytes": payload_offset + cursor,
        "mtp_objects": len(plans),
        "mtp_model": str(model.resolve()),
        "encoders": _ENCODERS,
    }
    receipt = out_dir / "delta.json"
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-artifact", required=True, type=Path)
    parser.add_argument("--mtp-model", required=True, type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="the complete output artifact")
    target.add_argument(
        "--delta-out",
        type=Path,
        help="write head.bin and tail.bin for a base whose payloads are elsewhere; "
        "--base-artifact then only needs the base's first bytes with the directory",
    )
    args = parser.parse_args()
    torch.set_num_threads(_THREADS)
    try:
        if args.delta_out:
            print(write_delta(args.base_artifact, args.mtp_model, args.delta_out))
        else:
            print(append(args.base_artifact, args.mtp_model, args.out))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
