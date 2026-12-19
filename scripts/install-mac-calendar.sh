#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
app="$HOME/Applications/My Agents Calendar.app"
mkdir -p "$app/Contents/MacOS"
cat > "$app/Contents/Info.plist" <<'PLIST'
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>dev.aiagate.my-agents.calendar</string>
<key>CFBundleName</key><string>My Agents Calendar</string>
<key>CFBundleExecutable</key><string>CalendarReader</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSUIElement</key><true/>
<key>NSCalendarsFullAccessUsageDescription</key>
<string>my-agents が予定とカレンダーを読み取り、依頼に応じて作成・編集・削除します。</string>
<key>NSRemindersFullAccessUsageDescription</key>
<string>my-agents がリマインダーとリストを読み取り、依頼に応じて作成・編集・削除します。</string>
</dict></plist>
PLIST
swiftc src/my_agents/agents/harness/mac_calendar.swift -o "$app/Contents/MacOS/CalendarReader"
codesign --force --sign - "$app"
