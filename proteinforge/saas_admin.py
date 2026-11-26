"""SaaS 租户与模型 Provider 管理 CLI。"""

from __future__ import annotations

import argparse
import json
import os

from .saas_store import DEFAULT_SAAS_DB, SaaSStore


def main() -> None:
    parser = argparse.ArgumentParser(description="ProteinForge Design SaaS 管理工具")
    parser.add_argument("--db", default=os.environ.get("PROTEINFORGE_SAAS_DB", DEFAULT_SAAS_DB))
    sub = parser.add_subparsers(dest="command", required=True)

    tenant = sub.add_parser("create-tenant", help="创建租户并生成仅显示一次的 API Key")
    tenant.add_argument("--name", required=True)
    tenant.add_argument("--quota", type=int, default=10000, help="月度候选配额")
    tenant.add_argument("--max-active-jobs", type=int, default=2)
    tenant.add_argument("--plan", default="research")

    state = sub.add_parser("set-tenant-active", help="启用或停用租户")
    state.add_argument("--tenant-id", required=True)
    state.add_argument("--active", choices=["true", "false"], required=True)

    provider = sub.add_parser("create-provider", help="配置管理员信任的真实模型 Provider")
    provider.add_argument("--name", required=True)
    provider.add_argument("--design-url", required=True)
    provider.add_argument("--structure-url", required=True)
    provider.add_argument("--model", required=True)
    provider.add_argument("--design-path", default="/design")
    provider.add_argument("--structure-path", default="/structure")
    provider.add_argument("--api-key-env", default="", help="保存环境变量名，不保存密钥本身")
    provider.add_argument("--timeout", type=float, default=120.0)

    sub.add_parser("list-providers", help="列出已启用的 Provider")
    args = parser.parse_args()
    store = SaaSStore(args.db)

    if args.command == "create-tenant":
        tenant_id, api_key = store.create_tenant(
            args.name, args.quota, args.max_active_jobs, args.plan)
        print(json.dumps({
            "tenant_id": tenant_id,
            "api_key": api_key,
            "warning": "API Key 仅显示这一次，请立即安全保存",
        }, ensure_ascii=False, indent=2))
    elif args.command == "set-tenant-active":
        store.set_tenant_active(args.tenant_id, args.active == "true")
        print(json.dumps({"tenant_id": args.tenant_id, "active": args.active == "true"}))
    elif args.command == "create-provider":
        provider_id = store.create_provider(
            args.name, args.design_url, args.structure_url, args.model,
            api_key_env=args.api_key_env, design_path=args.design_path,
            structure_path=args.structure_path, timeout=args.timeout)
        print(json.dumps({"provider_id": provider_id, "name": args.name}, ensure_ascii=False))
    elif args.command == "list-providers":
        print(json.dumps(store.list_providers(), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
