#!/usr/bin/env python3
"""Small HuggingFace downloader wrapper for model or dataset snapshots."""

import argparse
import os
import subprocess
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None


def install_dependencies(args):
    global snapshot_download

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("Installing huggingface_hub...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "huggingface_hub>=0.19.0"]
        )
        from huggingface_hub import snapshot_download as installed_snapshot_download

        snapshot_download = installed_snapshot_download

    if args.enable_hf_transfer:
        try:
            import hf_transfer  # noqa: F401
        except ImportError:
            print("Installing hf-transfer...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "hf-transfer"]
            )


def apply_network_env(args, env=None):
    target_env = env if env is not None else os.environ

    if args.enable_hf_transfer:
        target_env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if args.disable_xet:
        target_env["HF_HUB_DISABLE_XET"] = "1"
    if args.mirror:
        target_env["HF_ENDPOINT"] = args.mirror
        print(f"Using HuggingFace endpoint: {args.mirror}")
    if args.proxy:
        target_env["HTTP_PROXY"] = args.proxy
        target_env["HTTPS_PROXY"] = args.proxy

    return target_env


def download_with_cli(args):
    env = apply_network_env(args, os.environ.copy())
    cmd = [
        "hf",
        "download",
        args.repo,
        "--repo-type",
        args.repo_type,
        "--local-dir",
        args.local_dir,
    ]

    for pattern in args.include or []:
        cmd.extend(["--include", pattern])
    for pattern in args.exclude or []:
        cmd.extend(["--exclude", pattern])
    if args.token:
        cmd.extend(["--token", args.token])

    print(f"Running: {' '.join(cmd)}")
    if args.enable_hf_transfer:
        print("hf_transfer is enabled.")

    process = subprocess.Popen(cmd, env=env)
    process.wait()
    if process.returncode != 0:
        print("Download failed.")
        sys.exit(process.returncode)

    print("Download complete.")


def download_with_snapshot(args):
    apply_network_env(args)

    kwargs = {
        "repo_id": args.repo,
        "repo_type": args.repo_type,
        "local_dir": args.local_dir,
    }
    if args.include:
        kwargs["allow_patterns"] = args.include
    if args.exclude:
        kwargs["ignore_patterns"] = args.exclude
    if args.token:
        kwargs["token"] = args.token
    if args.mirror:
        kwargs["endpoint"] = args.mirror

    print(f"snapshot_download args: {kwargs}")
    try:
        snapshot_download(**kwargs)
    except Exception as exc:
        print(f"Download failed: {exc}")
        sys.exit(1)

    print("Download complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Download HuggingFace resources.")
    parser.add_argument("repo", help="Repo id, for example BAAI/bge-m3")
    parser.add_argument(
        "--repo-type",
        choices=["model", "dataset"],
        default="model",
        help="Resource type.",
    )
    parser.add_argument("--local-dir", required=True, help="Local output directory.")
    parser.add_argument(
        "--method",
        choices=["cli", "snapshot"],
        default="cli",
        help="Download method.",
    )
    parser.add_argument(
        "--enable-hf-transfer",
        action="store_true",
        help="Enable hf_transfer acceleration for CLI downloads.",
    )
    parser.add_argument(
        "--disable-xet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable HuggingFace Xet/CAS download path.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="HuggingFace token for private resources.",
    )
    parser.add_argument("--proxy", help="Proxy URL, for example http://127.0.0.1:7890")
    parser.add_argument(
        "--mirror",
        help="HuggingFace endpoint mirror, for example https://hf-mirror.com",
    )
    parser.add_argument(
        "--include",
        action="append",
        help="Include glob pattern. Can be used multiple times.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        help="Exclude glob pattern. Can be used multiple times.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if "/" not in args.repo:
        sys.exit("Repo id must be in namespace/name format.")

    install_dependencies(args)
    os.makedirs(args.local_dir, exist_ok=True)

    if args.method == "cli":
        download_with_cli(args)
    else:
        download_with_snapshot(args)


if __name__ == "__main__":
    main()
