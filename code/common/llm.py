"""LLM 客户端抽象：mock（离线确定性）与 OpenAI 兼容 API 双模式。

- mock 模式：零成本冒烟，行为由 system prompt 里的 [MOCK:*] 标记分发，
  内嵌 toy 任务的真实计算逻辑，可在无 key、无网络下端到端跑通。
- api 模式：任意 OpenAI 兼容端点（/chat/completions），换模型只改环境变量。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests

from common.schema import Usage


def extract_json(text: str):
    """健壮 JSON 提取：裸解析 → 剥 markdown 围栏 → 取首个 {...} 块。

    DeepSeek 等模型常把 JSON 包在 ```json 围栏或说明文字里，统一走这里解析。
    失败返回 None，由调用方按"解析失败"如实记录。
    """
    if not text:
        return None
    t = text.strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


class LLMResponse:
    def __init__(self, content: str, usage: Usage | None = None, finish_reason: str | None = None):
        self.content = content
        self.usage = usage or Usage(api_calls=1)
        self.finish_reason = finish_reason


def load_env(path: str | Path = ".env") -> None:
    """极简 .env 加载，避免额外依赖。"""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


class MockClient:
    """确定性 mock。分发规则：system 消息含 [MOCK:solver] / [MOCK:verifier] / [MOCK:attributor]。"""

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 1024, **kw) -> LLMResponse:
        system = messages[0]["content"] if messages else ""
        if "[MOCK:solver" in system:
            return self._solver(messages)
        if "[MOCK:verifier" in system:
            return self._verifier(messages)
        if "[MOCK:attributor" in system:
            return self._attributor(messages)
        return LLMResponse(content=json.dumps({"note": "mock default response"}))

    # --- solver：无反馈时按注入缺陷计算（硬题丢乘法项）；带 feedback 时给出正确答案 ---
    def _solver(self, messages) -> LLMResponse:
        from tasks.toy import buggy_eval, safe_eval

        payload = json.loads(messages[-1]["content"])
        expr = payload["expression"]
        if "feedback" in payload:
            ans = safe_eval(expr)  # 修复态：完整正确计算
        else:
            ans = buggy_eval(expr)  # 缺陷态：模拟 solver 能力缺口
        return LLMResponse(content=json.dumps({"answer": ans}))

    # --- verifier：v0 橡皮图章恒 OK；v1 独立重算并比对 ---
    def _verifier(self, messages) -> LLMResponse:
        from tasks.toy import safe_eval

        system = messages[0]["content"]
        payload = json.loads(messages[-1]["content"])
        correct = safe_eval(payload["expression"])
        if "v1" in system and payload["answer"] != correct:
            return LLMResponse(content=json.dumps(
                {"verdict": "WRONG", "expected": correct, "reason": "recompute mismatch"}))
        return LLMResponse(content=json.dumps({"verdict": "OK"}))

    # --- attributor：有内容时独立重算归因；无内容（single_agent 视图）时用频次启发式 ---
    def _attributor(self, messages) -> LLMResponse:
        from tasks.toy import safe_eval

        payload = json.loads(messages[-1]["content"])
        if "log_prefix" in payload:
            # step_by_step 视图：只判断当前步是否出错（求解步答案≠独立重算即 mistake）
            cur = payload.get("current_step_id")
            step = next((s for s in payload["log_prefix"] if s["step_id"] == cur), None)
            if step and step.get("agent") == "solver" and step.get("role") == "solve":
                expr = json.loads(step["input"])["expression"]
                ans = json.loads(step["output"]).get("answer")
                if ans is not None and ans != safe_eval(expr):
                    return LLMResponse(content=json.dumps(
                        {"mistake": True, "agent": "solver", "reason": "recompute mismatch"}))
            return LLMResponse(content=json.dumps({"mistake": False, "reason": "step looks fine"}))
        steps = payload["steps"]
        has_content = bool(steps and steps[0].get("input"))
        if has_content:
            # 找第一个输出与独立重算不符的求解步
            for s in steps:
                if s["agent"] == "solver" and s["role"] == "solve":
                    expr = json.loads(s["input"])["expression"]
                    ans = json.loads(s["output"]).get("answer")
                    if ans is not None and ans != safe_eval(expr):
                        return LLMResponse(content=json.dumps(
                            {"agent": s["agent"], "step_id": s["step_id"],
                             "reason": f"answer {ans} != independent recompute {safe_eval(expr)}"}))
            return LLMResponse(content=json.dumps(
                {"agent": steps[-1]["agent"], "step_id": steps[-1]["step_id"],
                 "reason": "recompute found no mismatch"}))
        # single-agent 视图：偏好出现过的求解方 agent（弱基线，如实反映该视图的信息上限）
        agents = [s["agent"] for s in steps if s.get("role") == "solve"] or \
                 [s["agent"] for s in steps]
        pick = max(set(agents), key=agents.count) if agents else None
        return LLMResponse(content=json.dumps(
            {"agent": pick, "step_id": steps[0]["step_id"] if steps else None,
             "reason": "frequency heuristic without content"}))


class OpenAICompatClient:
    """任意 OpenAI 兼容端点。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 8192, **kw) -> LLMResponse:
        import time

        last_err = None
        for attempt in range(4):  # 瞬时网络错误/5xx 指数退避重试
            try:
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "messages": messages,
                          "temperature": temperature, "max_tokens": max_tokens},
                    allow_redirects=False,
                    timeout=300,
                )
                if 300 <= r.status_code < 400 or r.status_code == 429:
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                if e.response is not None and e.response.status_code < 500 and e.response.status_code != 429:
                    raise
                last_err = e
                if attempt < 3:
                    time.sleep(2 ** attempt * 2)
        else:
            raise last_err
        data = r.json()
        u = data.get("usage", {}) or {}
        usage = Usage(prompt_tokens=u.get("prompt_tokens", 0),
                      completion_tokens=u.get("completion_tokens", 0), api_calls=1)
        choice = data["choices"][0]
        return LLMResponse(content=choice["message"]["content"] or "",
                           usage=usage, finish_reason=choice.get("finish_reason"))


def get_client(mode: str | None = None) -> tuple[object, str]:
    """返回 (client, 生效模式)。mode 显式指定优先生效，否则按环境变量判断。"""
    if mode == "mock":
        return MockClient(), "mock"
    load_env(Path(__file__).resolve().parents[2] / ".env")
    load_env(Path(__file__).resolve().parents[1] / ".env")
    mode = mode or os.environ.get("COE303_LLM_MODE", "")
    if mode == "api" or (not mode and os.environ.get("OPENAI_API_KEY")):
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key or "替换" in api_key or api_key.startswith("sk-xxx"):
            raise RuntimeError(
                "API 模式但 key 未填写：请编辑 code/.env，把 OPENAI_API_KEY 换成真实 DeepSeek 密钥"
                "（https://platform.deepseek.com 申请），或先用默认 mock 模式冒烟。")
        return OpenAICompatClient(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            api_key=api_key,
            model=os.environ.get("COE303_MODEL", "deepseek-flash").strip(),
        ), "api"
    return MockClient(), "mock"
