import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

globalThis.window = globalThis;

const { WEB_SETTINGS_GROUPS } = await import("../src/features/tools/web_settings/schema.js");
const autoUpdateControllerSource = await readFile(
  new URL("../src/features/tools/web_settings/controller.js", import.meta.url),
  "utf8",
);
const toolsRuntimeSource = await readFile(
  new URL("../src/features/tools/runtime.js", import.meta.url),
  "utf8",
);

test("auto update reboot exposes off, Park, and one-second disengage or offroad choices", () => {
  const generalItems = WEB_SETTINGS_GROUPS.find((group) => group.id === "general")?.items || [];
  const reboot = generalItems.find((item) => item.id === "auto_update_reboot");

  assert.ok(reboot);
  assert.deepEqual(reboot.options.map((option) => option.value), ["off", "park", "disengaged"]);
  assert.equal(reboot.options[1].labelKey, "web_auto_update_reboot_park");
  assert.equal(reboot.options[2].labelKey, "web_auto_update_reboot_disengaged_or_offroad");
});

test("persistent automatic update failures surface once in Web and override stale update counts", () => {
  assert.match(autoUpdateControllerSource, /\["error", "reboot_blocked"\]/);
  assert.match(autoUpdateControllerSource, /lastAutoUpdateErrorEventId/);
  assert.match(autoUpdateControllerSource, /showAppToast/);
  assert.match(toolsRuntimeSource, /status\.auto_update/);
  assert.match(toolsRuntimeSource, /const hasUpdates = behind > 0 && !hasError/);
});

test("Git contention shows waiting without a false error or up-to-date badge", () => {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, { classList: { toggle() {} }, dataset: {}, removeAttribute() {} });
      return elements.get(id);
    },
  };
  const start = toolsRuntimeSource.indexOf("function renderGitPullStatus(");
  const end = toolsRuntimeSource.indexOf("async function refreshGitPullStatus(", start);
  const render = new Function("document", "getUIText", `${toolsRuntimeSource.slice(start, end)}; return renderGitPullStatus;`)(document, (_, fallback) => fallback);
  render({ state: "busy", behind: 3 });
  assert.equal(elements.get("gitPullBadge").dataset.state, "waiting");
  assert.equal(elements.get("gitPullBadge").textContent, "…");
  render({ state: "busy", auto_update: { status: "error", error: "previous failure" } });
  assert.equal(elements.get("gitPullBadge").dataset.state, "error");
  render({ state: "ok", behind: 0, auto_update: { status: "idle" } });
  assert.equal(elements.get("gitPullBadge").dataset.state, "current");
});

function statusPage(getJson, hidden = false) {
  const listeners = {};
  const document = {
    hidden,
    addEventListener(name, fn) { listeners[name] = fn; },
  };
  const window = { setInterval(fn) { listeners.poll = fn; return 1; } };
  const states = [];
  const start = toolsRuntimeSource.indexOf("async function refreshGitPullStatus(");
  const end = toolsRuntimeSource.indexOf("function getToolCommandPreview(", start);
  const init = new Function("getJson", "document", "window", "renderGitPullStatus", "hasFreshPageData", `
    let gitPullStatusPromise = null, gitPullStatusTimer = null, gitPullStatusLoadedAt = 0;
    let gitPullStatusVisibilityBound = false;
    const GIT_PULL_STATUS_CLIENT_INTERVAL_MS = 10000;
    ${toolsRuntimeSource.slice(start, end)}
    return { start: startGitPullStatusPolling, refresh: refreshGitPullStatus };
  `);
  return { document, listeners, states, ...init(getJson, document, window, s => states.push(s), () => false) };
}

test("opening Carrot Web checks the remote once, even when Tools opens at the same time", async () => {
  assert.match(toolsRuntimeSource, /addEventListener\("DOMContentLoaded", startGitPullStatusPolling/);
  const urls = [];
  const page = statusPage(async url => {
    urls.push(url);
    return { state: "ok", behind: 3 };
  });
  page.start();
  page.start();
  page.listeners.visibilitychange();
  assert.equal(page.states[0].state, "busy");
  await page.refresh({ force: true });
  assert.deepEqual(urls, ["/api/tools/git_status?force=1"]);
  assert.equal(page.states.at(-1).behind, 3);
  page.listeners.poll();
  await page.refresh();
  assert.equal(urls.at(-1), "/api/tools/git_status");
  page.document.hidden = true;
  page.listeners.poll();
  page.listeners.visibilitychange();
  assert.equal(urls.length, 2);
  page.document.hidden = false;
  page.listeners.visibilitychange();
  await page.refresh();
  assert.equal(urls[2], "/api/tools/git_status?force=1");
});

test("a hidden launch waits for visibility and a failed check never reports up to date", async () => {
  let requests = 0;
  const page = statusPage(async () => {
    requests++;
    if (requests === 1) throw new Error("offline");
    return { state: "ok", behind: 0 };
  }, true);
  page.start();
  assert.equal(requests, 0);
  page.document.hidden = false;
  page.listeners.visibilitychange();
  await page.refresh();
  assert.equal(page.states.at(-1).state, "error");
  await page.refresh({ force: true });
  assert.equal(page.states.at(-1).state, "ok");
});
