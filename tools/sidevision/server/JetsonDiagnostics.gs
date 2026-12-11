/* Tokenless, write-only Jetson intake. Never return credentials or report bodies. */
const JD12_REPOSITORY = 'go1sk1/carrot-wip-yolo26s';
const JD12_LIMIT = 768 * 1024;
function jd12Git_(path, method, data) {
  const token = PropertiesService.getScriptProperties().getProperty('JETSON_GITHUB_TOKEN');
  if (!token) throw Error('NOT_CONFIGURED');
  const opts = {method: method || 'get', muteHttpExceptions: true, followRedirects: false,
    headers: {Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}};
  if (data) {opts.contentType = 'application/json'; opts.payload = JSON.stringify(data);}
  const response = UrlFetchApp.fetch('https://api.github.com/repos/' + JD12_REPOSITORY + path, opts);
  let value = null;
  try {value = JSON.parse(response.getContentText());} catch (_) {}
  return {code: response.getResponseCode(), value: value};
}
function jd12Require_(r, codes) {
  if (!codes.includes(r.code)) throw Error('GITHUB_UNAVAILABLE');
  return r.value;
}
function jd12Digest_(bytes, kind) {
  return Utilities.computeDigest(kind, bytes).map(x => ((x + 256) % 256).toString(16).padStart(2, '0')).join('');
}
function jd12Validate_(e) {
  if (!e || Object.keys(e).sort().join(',') !== 'id,report_json,schema' || e.schema !== 12 ||
      !/^[a-f0-9]{64}$/.test(e.id) || typeof e.report_json !== 'string') throw Error('INVALID_REPORT');
  const bytes = Utilities.newBlob(e.report_json).getBytes();
  if (bytes.length > JD12_LIMIT || hash_(e.report_json) !== e.id) throw Error('INVALID_REPORT');
  const report = JSON.parse(e.report_json);
  if (!report || report.schema !== 'sidevision-github-diagnostics-v1' || !/^[a-f0-9]{32}$/.test(report.request_id) ||
      !report.diagnostics || typeof report.diagnostics !== 'object' || !report.driving_model_trials ||
      typeof report.created_utc !== 'string' || !/^\d{4}-\d{2}-\d{2}T/.test(report.created_utc) ||
      !Number.isFinite(Date.parse(report.created_utc))) throw Error('INVALID_REPORT');
  // Refuse accidentally supplied credentials, even if a client failed to redact.
  if (/(?:github_pat_[A-Za-z0-9_]{10,}|gh[pousr]_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9_.-]{10,})/.test(e.report_json)) throw Error('INVALID_REPORT');
  const header = Utilities.newBlob('blob ' + bytes.length + '\0').getBytes();
  return {id: e.id, report: report, bytes: bytes,
    blob: jd12Digest_(header.concat(bytes), Utilities.DigestAlgorithm.SHA_1),
    path: 'diagnostic-reports/' + report.created_utc.slice(0, 10) + '/' + report.request_id + '.json'};
}
function jd12Marker_(v) {return '<!-- sidevision-report:' + v.report.request_id + ' -->';}
function jd12Match_(issue, v) {
  return issue && !issue.pull_request && Number.isSafeInteger(issue.number) && issue.number > 0 &&
    typeof issue.body === 'string' && issue.body.includes(jd12Marker_(v));
}
function jd12Receipt_(v, s) {
  return {ok: true, schema: 12, id: v.id, repository: JD12_REPOSITORY, number: s.issue,
    receipt: 'JS-' + s.issue, issue_url: 'https://github.com/' + JD12_REPOSITORY + '/issues/' + s.issue,
    file_url: s.file, sha256: v.id};
}
function jd12Post_(e) {
  let v;
  try {v = jd12Validate_(e);} catch (_) {return {ok: false, code: 'INVALID_REPORT', retry: false};}
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(5000)) return {ok: false, code: 'BUSY', retry: true};
  try {
    const p = PropertiesService.getScriptProperties(), now = Date.now(), key = 'jd12_' + v.id;
    const minute = String(Math.floor(now / 60000)), day = new Date(now).toISOString().slice(0, 10);
    const count = p.getProperty('jd12_day') === day ? Number(p.getProperty('jd12_count') || 0) : 0;
    const calls = p.getProperty('jd12_minute') === minute ? Number(p.getProperty('jd12_calls') || 0) : 0;
    if (count >= 200 || calls >= 15) return {ok: false, code: 'RATE_LIMIT', retry: true};
    p.setProperties({jd12_day: day, jd12_count: String(count + 1), jd12_minute: minute, jd12_calls: String(calls + 1)});
    // Metadata only, bounded retention. Unresolved writes are kept for reconciliation.
    const all = p.getProperties();
    for (const k of Object.keys(all)) if (/^jd12_[a-f0-9]{64}$/.test(k)) {
      try {const old = JSON.parse(all[k]); if (old.issue && now - old.at > 30 * 86400000) p.deleteProperty(k);} catch (_) {}
    }
    let s = JSON.parse(p.getProperty(key) || 'null') || {at: now};
    if (s.issue) return jd12Receipt_(v, s);
    const save = () => p.setProperty(key, JSON.stringify(s));
    const found = jd12Git_('/contents/' + v.path);
    let file;
    if (found.code === 404) {
      if (Object.keys(all).filter(k => /^jd12_[a-f0-9]{64}$/.test(k)).length >= 800) throw Error('RATE_LIMIT');
      file = jd12Require_(jd12Git_('/contents/' + v.path, 'put',
        {message: 'Jetson diagnostic ' + v.id.slice(0, 16), content: Utilities.base64Encode(v.bytes)}), [201]).content;
    } else file = jd12Require_(found, [200]);
    if (!file || file.sha !== v.blob || typeof file.html_url !== 'string' ||
        !file.html_url.startsWith('https://github.com/' + JD12_REPOSITORY + '/blob/')) throw Error('FILE_MISMATCH');
    s.file = file.html_url; save();
    let issue = null;
    // Recover both old direct-browser submissions and a lost server POST response.
    const since = encodeURIComponent(new Date(Date.parse(v.report.created_utc) - 300000).toISOString());
    for (let page = 1; page <= 10; page++) {
      const rows = jd12Require_(jd12Git_('/issues?state=all&sort=created&direction=desc&per_page=100&page=' + page + '&since=' + since), [200]);
      if (!Array.isArray(rows)) throw Error('GITHUB_UNAVAILABLE');
      issue = rows.find(i => jd12Match_(i, v));
      if (issue || rows.length < 100) break;
      if (page === 10) throw Error('RECEIPT_PENDING');
    }
    if (!issue) {
      if (s.pending) throw Error('RECEIPT_PENDING');
      s.pending = true; save();
      const body = jd12Marker_(v) + '\n## 젯슨뷰어 진단 접수\n\n[진단 파일](' + s.file + ')\n\nSHA-256: `' + v.id + '`\n\n' +
        '인식 대기 원인·상세 진단·주행모델 시험 상태와 최근 완료 기록의 판단 데이터를 포함합니다. 영상·원본 rlog는 제외하며 수집 범위·누락은 파일에 표시됩니다.\n\n익명 접수이므로 기기 신원과 보고 내용은 검증되지 않았습니다.';
      const response = jd12Git_('/issues', 'post', {title: '[젯슨뷰어 진단] ' + v.report.created_utc.slice(0, 19) + ' ' + v.id.slice(0, 8), body: body});
      if ([400, 401, 403, 404, 410, 422, 429].includes(response.code)) {s.pending = false; save();}
      issue = jd12Require_(response, [201]);
    }
    if (!jd12Match_(issue, v)) throw Error('RECEIPT_PENDING');
    s.issue = issue.number; s.pending = false; save();
    return jd12Receipt_(v, s);
  } catch (error) {
    const code = ['NOT_CONFIGURED', 'RATE_LIMIT', 'RECEIPT_PENDING', 'FILE_MISMATCH'].includes(error.message) ? error.message : 'SERVER_UNAVAILABLE';
    return {ok: false, code: code, retry: code !== 'FILE_MISMATCH'};
  } finally {lock.releaseLock();}
}
function verifyJetsonDiagnosticAccess() {
  const r = jd12Git_('/git/blobs', 'post', {content: 'SideVision diagnostic capability probe\n', encoding: 'utf-8'});
  console.log(JSON.stringify({repository: JD12_REPOSITORY, contents_write: r.code === 201, status: r.code}));
}
