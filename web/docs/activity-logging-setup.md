# Anonymous site activity log

This optional Google Apps Script integration writes only page visits and clicks on buttons or links to a Google Sheet. It does not add names, email addresses, IP addresses, browser details, form values, prediction inputs or outputs, support questions, or message text to the sheet. The session ID is random and stored for the current browser tab session.

The sheet contains five columns: UTC timestamp, anonymous session ID, event, page path, and action key. The deployed Apps Script URL is configured as the app default; `NEXT_PUBLIC_ACTIVITY_LOG_URL` can override it for a different deployment.

## Create the sheet and Apps Script endpoint

1. Create a Google Sheet for the activity log. Copy its ID from the URL: the text between `/d/` and `/edit`.
2. In that sheet, choose **Extensions → Apps Script**.
3. Replace the starter script with the contents of [`../apps-script/Code.gs`](../apps-script/Code.gs), then save.
4. In Apps Script, open **Project Settings → Script Properties → Add script property**. Set the property name to `SPREADSHEET_ID` and its value to the sheet ID from step 1.
5. Choose **Deploy → New deployment → Web app**. Set **Execute as** to your account and **Who has access** to **Anyone** so visitors can post anonymous activity records. Deploy and complete Google's authorization prompt for this script.
6. Copy the web app URL ending in `/exec`. Opening it should show `{"ok":true,"service":"zoi-activity-log"}`.

The sheet itself can remain private. The web app URL accepts only small, validated page and action records; its script writes them using the owner's access.

## Connect the website

1. Redeploy the website after adding the Apps Script URL in `web/src/components/activity-logger.tsx`.
2. If deploying through Vercel, the app default already contains the URL; no Vercel environment variable is required. To replace the script deployment later, set `NEXT_PUBLIC_ACTIVITY_LOG_URL` in Vercel and redeploy.
3. Open the website, visit a couple of pages, and use a button or link. New rows should appear in the `Activity Log` sheet.

For local development, the app default already points to this script. Do not place the sheet ID in the website environment variables; only the Apps Script project needs it.

When asking for help connecting an existing sheet, share the Apps Script web app `/exec` URL. A spreadsheet URL alone cannot receive browser activity records. Keep the spreadsheet private and do not share your Google password or an OAuth token.
