const ACTIVITY_SHEET_NAME = "Activity Log";
constSA ACTIVITY_HEADERS = ["Timestamp (UTC)", "Anonymous session", "Event", "Page", "Action"];
const ALLOWED_EVENTS = new Set(["page_view", "ui_action"]);
const SESSION_ID_PATTERN = /^[a-f0-9-]{36}$/;
const PAGE_PATTERN = /^\/(?:[A-Za-z0-9_-]+\/?)*$/;
const ACTION_PATTERN = /^[a-z0-9][a-z0-9_-]{0,47}$/;

function doGet() {
  return jsonResponse_({ ok: true, service: "zoi-activity-log" });
}

function doPost(event) {
  try {
    const record = parseRecord_(event);
    if (!record) return jsonResponse_({ ok: false, error: "Invalid activity record" });

    if (isRateLimited_(record.sessionId)) {
      return jsonResponse_({ ok: true, accepted: false });
    }

    appendRecord_(record);
    return jsonResponse_({ ok: true, accepted: true });
  } catch (error) {
    console.error("Activity log write failed", error);
    return jsonResponse_({ ok: false, error: "Activity log unavailable" });
  }
}

function parseRecord_(event) {
  const raw = event && event.postData && event.postData.contents;
  if (typeof raw !== "string" || raw.length > 2048) return null;

  let input;
  try {
    input = JSON.parse(raw);
  } catch (_error) {
    return null;
  }

  if (!input || typeof input !== "object") return null;
  const sessionId = typeof input.sessionId === "string" ? input.sessionId : "";
  const eventName = typeof input.event === "string" ? input.event : "";
  const page = typeof input.page === "string" ? input.page : "";
  const action = typeof input.action === "string" ? input.action : "";

  if (!SESSION_ID_PATTERN.test(sessionId) || !ALLOWED_EVENTS.has(eventName)) return null;
  if (page.length > 100 || !PAGE_PATTERN.test(page)) return null;
  if (eventName === "page_view" && action !== "") return null;
  if (eventName === "ui_action" && !ACTION_PATTERN.test(action)) return null;

  return { sessionId, event: eventName, page, action };
}

function isRateLimited_(sessionId) {
  const cache = CacheService.getScriptCache();
  const key = "activity:" + sessionId;
  const count = Number(cache.get(key) || "0");
  if (count >= 90) return true;
  cache.put(key, String(count + 1), 60);
  return false;
}

function appendRecord_(record) {
  const spreadsheetId = PropertiesService.getScriptProperties().getProperty("SPREADSHEET_ID");
  if (!spreadsheetId) throw new Error("Set the SPREADSHEET_ID script property before deploying.");

  const lock = LockService.getScriptLock();
  lock.waitLock(5000);
  try {
    const spreadsheet = SpreadsheetApp.openById(spreadsheetId);
    let sheet = spreadsheet.getSheetByName(ACTIVITY_SHEET_NAME);
    if (!sheet) sheet = spreadsheet.insertSheet(ACTIVITY_SHEET_NAME);
    if (sheet.getLastRow() === 0) {
      sheet.appendRow(ACTIVITY_HEADERS);
      sheet.setFrozenRows(1);
    }

    const timestamp = Utilities.formatDate(new Date(), "Etc/UTC", "yyyy-MM-dd'T'HH:mm:ss'Z'");
    sheet.appendRow([timestamp, record.sessionId, record.event, record.page, record.action]);
  } finally {
    lock.releaseLock();
  }
}

function jsonResponse_(value) {
  return ContentService
    .createTextOutput(JSON.stringify(value))
    .setMimeType(ContentService.MimeType.JSON);
}
