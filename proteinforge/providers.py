"""管理员配置的真实设计与结构模型 HTTP Provider。"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import requests

from . import amino_acids as AA
from . import structure_prediction as SP


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProviderSettings:
    design_url: str
    structure_url: str
    api_key_env: str = ""
    model: str = "configured-model"
    timeout: float = 120.0


def _endpoint(base_url: str, path: str) -> str:
    base_url = str(base_url or "").strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ProviderError("Provider URL 必须是完整的 http/https 地址")
    return base_url + "/" + str(path or "").lstrip("/")


def _headers(settings: ProviderSettings, request_id: str = "") -> Dict[str, str]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if settings.api_key_env:
        secret = os.environ.get(settings.api_key_env, "")
        if not secret:
            raise ProviderError(f"Provider 密钥环境变量未设置：{settings.api_key_env}")
        headers["Authorization"] = f"Bearer {secret}"
    if request_id:
        headers["Idempotency-Key"] = request_id
    return headers


def _check_response(response: requests.Response) -> None:
    if response.ok:
        return
    detail = response.text[:300].replace("\n", " ")
    raise ProviderError(f"Provider 返回 HTTP {response.status_code}：{detail}")


class HttpDesignProvider:
    def __init__(self, settings: ProviderSettings, design_path: str = "/design"):
        self.settings = settings
        self.design_path = design_path

    def generate(self, seed_sequence: str, n_candidates: int, objective: str,
                 constraints: Optional[dict], exclude_sequences: List[str],
                 seed: int, request_id: str = "") -> List[Dict[str, object]]:
        payload = {
            "model": self.settings.model,
            "seed_sequence": seed_sequence,
            "n_candidates": int(n_candidates),
            "objective": objective,
            "constraints": constraints or {},
            "exclude_sequences": exclude_sequences,
            "seed": int(seed),
            "policy": "benign_research_only",
        }
        started = time.time()
        try:
            response = requests.post(
                _endpoint(self.settings.design_url, self.design_path),
                json=payload, headers=_headers(self.settings, request_id),
                timeout=self.settings.timeout)
            _check_response(response)
            data = response.json()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"设计 Provider 调用失败：{exc}") from exc
        rows = data.get("sequences") if isinstance(data, dict) else None
        if rows is None and isinstance(data, dict) and isinstance(data.get("data"), dict):
            rows = data["data"].get("sequences")
        if not isinstance(rows, list):
            raise ProviderError("设计 Provider 响应缺少 sequences 数组")
        out: List[Dict[str, object]] = []
        seen = {str(seq).strip().upper() for seq in exclude_sequences}
        for row in rows:
            if len(out) >= int(n_candidates):
                break
            source = dict(row) if isinstance(row, dict) else {"sequence": str(row)}
            clean, warns = AA.validate_sequence(str(source.get("sequence", "")))
            if not clean or clean in seen:
                continue
            seen.add(clean)
            out.append({
                **source,
                "sequence": clean,
                "strategy": "external_design",
                "strategy_label": f"外部设计模型（{self.settings.model}）",
                "provider_model": self.settings.model,
                "provider_latency": round(time.time() - started, 3),
                "warnings": list(warns),
            })
        return out


class HttpStructureProvider:
    def __init__(self, settings: ProviderSettings, structure_path: str = "/structure"):
        self.settings = settings
        self.structure_path = structure_path

    def _structure_from_pdb(self, pdb_text: str, sequence: str) -> dict:
        atoms = SP.parse_pdb_atoms(pdb_text, "A")
        resnames = SP.parse_pdb_resnames(pdb_text, "A")
        residues = []
        for number in sorted(atoms):
            resname = str(resnames.get(number, "")).upper()
            code = SP.THREE2ONE.get(resname, "")
            if not code:
                continue
            residues.append({
                "index": len(residues) + 1,
                "resnum": number,
                "resname": resname,
                "code": code,
                "atoms": atoms[number],
            })
        structure = {"residues": residues, "source": "external_structure_provider"}
        observed = "".join(row["code"] for row in residues)
        if len(residues) != len(sequence) or observed != sequence:
            raise ProviderError(
                f"Provider 结构与序列不一致：请求 {len(sequence)} aa，解析 {len(residues)} aa")
        return structure

    def predict(self, sequence: str) -> Dict[str, object]:
        started = time.time()
        try:
            response = requests.post(
                _endpoint(self.settings.structure_url, self.structure_path),
                json={"model": self.settings.model, "sequence": sequence,
                      "policy": "benign_research_only"},
                headers=_headers(self.settings), timeout=self.settings.timeout)
            _check_response(response)
            if len(response.content) > 5 * 1024 * 1024:
                raise ProviderError("Provider 结构响应超过 5 MB 限制")
            data = response.json()
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"结构 Provider 调用失败：{exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError("结构 Provider 响应必须是 JSON 对象")
        if data.get("ok") is False:
            return {"ok": False, "message": str(data.get("message") or "结构预测失败")}
        try:
            structure = data.get("structure")
            if structure is None:
                pdb_text = data.get("pdb") or data.get("pdb_text")
                if not isinstance(pdb_text, str) or not pdb_text.strip():
                    raise ProviderError("结构 Provider 响应缺少 structure 或 pdb")
                structure = self._structure_from_pdb(pdb_text, sequence)
            if not isinstance(structure, dict) or not isinstance(structure.get("residues"), list):
                raise ProviderError("结构 Provider 返回的 structure 格式无效")
            if len(structure["residues"]) != len(sequence):
                raise ProviderError("结构 Provider 返回的残基数与请求序列不一致")
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"结构 Provider 响应解析失败：{exc}") from exc
        plddt = data.get("mean_plddt", data.get("plddt"))
        if plddt is not None:
            plddt = max(0.0, min(100.0, float(plddt)))
        confidence = data.get("confidence")
        if confidence is None:
            confidence = (plddt / 100.0) if plddt is not None else 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        return {
            "ok": True,
            "structure": structure,
            "method": f"external:{self.settings.model}",
            "method_label": f"外部真实结构模型（{self.settings.model}）",
            "confidence": confidence,
            "plddt": plddt,
            "identity": float(data.get("identity", 0.0) or 0.0),
            "coverage": float(data.get("coverage", 1.0) or 0.0),
            "template_id": str(data.get("template_id") or ""),
            "elapsed": round(time.time() - started, 3),
            "warnings": list(data.get("warnings") or []),
        }


__all__ = ["ProviderSettings", "ProviderError", "HttpDesignProvider", "HttpStructureProvider"]
