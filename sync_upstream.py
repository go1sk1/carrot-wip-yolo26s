"""Mirror public upstream branch refs without rewriting user history."""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

UPSTREAM = "ajouatom/openpilot"
TARGET = "go1sk1/carrot-wip-yolo26s"
PROTECTED = ("sidevision", "baseline-", "sync-maintenance")
API = "https://api.github.com"

class Api:
    def __init__(self, token):
        self.token = token

    def request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Accept": "application/vnd.github+json",
                   "Authorization": "Bearer " + self.token,
                   "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "carrot-upstream-sync"}
        req = urllib.request.Request(API + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=45) as response:
            return json.load(response)

    def branches(self, repo):
        result = {}
        page = 1
        while True:
            rows = self.request("GET", f"/repos/{repo}/branches?per_page=100&page={page}")
            for row in rows:
                result[row["name"]] = row["commit"]["sha"]
            if len(rows) < 100:
                return result
            page += 1

def sync(api, apply=False):
    upstream = api.branches(UPSTREAM)
    target = api.branches(TARGET)
    records, errors = [], []
    for name, sha in sorted(upstream.items()):
        if name.startswith(PROTECTED):
            records.append({"branch": name, "result": "protected"})
            continue
        old = target.get(name)
        result = "unchanged"
        try:
            if old != sha:
                if old:
                    comparison = api.request("GET", f"/repos/{TARGET}/compare/{old}...{sha}")
                    if comparison["status"] != "ahead":
                        raise RuntimeError("non-fast-forward: preserved destination branch")
                result = "update" if old else "create"
                if apply:
                    if old:
                        ref = urllib.parse.quote(name, safe="")
                        current = api.request("GET", f"/repos/{TARGET}/git/ref/heads/{ref}")
                        if current["object"]["sha"] != old:
                            raise RuntimeError("destination changed during sync; retry next run")
                        api.request("PATCH", f"/repos/{TARGET}/git/refs/heads/{ref}",
                                    {"sha": sha, "force": False})
                    else:
                        api.request("POST", f"/repos/{TARGET}/git/refs",
                                    {"ref": "refs/heads/" + name, "sha": sha})
            records.append({"branch": name, "before": old, "after": sha, "result": result})
        except (urllib.error.HTTPError, RuntimeError) as exc:
            # Do not print response/request headers or credentials.
            message = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    message += ": " + json.loads(exc.read()).get("message", "")
                except (ValueError, OSError):
                    pass
            errors.append({"branch": name, "error": message})
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
                break  # Stop writes on permission denial; never try another API.
    report = {"upstream": UPSTREAM, "target": TARGET, "apply": apply,
              "branches": records, "errors": errors}
    print(json.dumps(report, indent=2))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write("## Upstream branch sync\n\n")
            out.write("| Branch | Result | Commit |\n|---|---|---|\n")
            for row in records:
                out.write(f"| {row['branch']} | {row['result']} | {row.get('after', '')[:12]} |\n")
            for row in errors:
                out.write(f"\nBlocked {row['branch']}: {row['error']}\n")
    return 1 if errors else 0

if __name__ == "__main__":
    if os.environ.get("GITHUB_REPOSITORY") != TARGET:
        raise SystemExit("This workflow is restricted to " + TARGET)
    raise SystemExit(sync(Api(os.environ["GITHUB_TOKEN"]), apply="--apply" in sys.argv))
