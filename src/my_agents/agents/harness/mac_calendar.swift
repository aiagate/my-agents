import AppKit
import CoreLocation
import EventKit
import Foundation

typealias JSON = [String: Any]

func finish(_ message: String) -> Never {
    FileHandle.standardOutput.write(Data(message.utf8))
    exit(0)
}

func output(_ object: Any) throws -> Never {
    FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: object))
    exit(0)
}

let calendar = Calendar(identifier: .gregorian)
let day = DateFormatter()
day.locale = Locale(identifier: "en_US_POSIX")
day.calendar = calendar
day.timeZone = calendar.timeZone
day.dateFormat = "yyyy-MM-dd"
let timestamp = ISO8601DateFormatter()
timestamp.timeZone = calendar.timeZone

struct Request: Decodable {
    enum Action: String, Decodable {
        case read, create, update, delete, updateSeries, deleteSeries, updateFuture, deleteFuture
        case calendarList, calendarCreate, calendarUpdate, calendarDelete
        case reminderList, reminderCreate, reminderUpdate, reminderDelete
    }
    let action: Action
    let day, through_day, event_id, title, start, end, calendar: String?
    let kind, reminder_id, source_id, color, view: String?
    let calendars: [String]?
    let details: Details?
    let completed: Bool?
}

struct Details: Decodable {
    let location, notes, url, timezone, availability, start, due, completed_at: String?
    let completed: Bool?
    let priority: Int?
    let place: Place?
    let alarms: [Alarm]?
    let recurrence: [Rule]?
}

struct Place: Decodable {
    let title: String
    let latitude, longitude, radius: Double
    func make() -> EKStructuredLocation {
        guard (-90...90).contains(latitude), (-180...180).contains(longitude), radius >= 0 else {
            finish("Invalid coordinates.")
        }
        let p = EKStructuredLocation(title: title)
        p.geoLocation = CLLocation(latitude: latitude, longitude: longitude)
        p.radius = radius
        return p
    }
}

func describePlace(_ p: EKStructuredLocation) -> JSON {
    var result: JSON = ["radius": p.radius]
    result["title"] = p.title
    result["latitude"] = p.geoLocation?.coordinate.latitude
    result["longitude"] = p.geoLocation?.coordinate.longitude
    return result
}

struct Alarm: Decodable {
    let offset_seconds: Double?
    let absolute, proximity, email, sound: String?
    let place: Place?
    func make() -> EKAlarm {
        guard [offset_seconds != nil, absolute != nil, proximity != nil].filter({ $0 }).count == 1,
            (place == nil) == (proximity == nil), email == nil || sound == nil
        else { finish("Invalid alarm options.") }
        let alarm: EKAlarm
        if let absolute {
            guard let date = timestamp.date(from: absolute) else { finish("Invalid alarm timestamp.") }
            alarm = EKAlarm(absoluteDate: date)
        } else {
            alarm = EKAlarm(relativeOffset: offset_seconds ?? 0)
            if let place {
                guard proximity == "enter" || proximity == "leave" else { finish("Invalid proximity.") }
                alarm.structuredLocation = place.make()
                alarm.proximity = proximity == "enter" ? .enter : .leave
            }
        }
        if let email { alarm.emailAddress = email }
        if let sound { alarm.soundName = sound }
        return alarm
    }
}

func describeAlarm(_ alarm: EKAlarm) -> JSON {
    var result: JSON = [:]
    if let place = alarm.structuredLocation {
        result["place"] = describePlace(place)
        result["proximity"] = alarm.proximity == .enter ? "enter" : "leave"
    } else if let date = alarm.absoluteDate {
        result["absolute"] = timestamp.string(from: date)
    } else {
        result["offset_seconds"] = alarm.relativeOffset
    }
    result["sound"] = alarm.soundName
    result["email"] = alarm.emailAddress
    return result
}

let frequencies: [String: EKRecurrenceFrequency] = [
    "daily": .daily, "weekly": .weekly, "monthly": .monthly, "yearly": .yearly,
]
struct Rule: Decodable {
    struct Weekday: Decodable { let day, ordinal: Int }
    let frequency: String
    let interval: Int
    let weekdays: [Weekday]?
    let month_days, months, year_weeks, year_days, positions: [Int]?
    let count: Int?
    let until: String?

    func make() -> EKRecurrenceRule {
        guard let freq = frequencies[frequency], interval > 0, count == nil || until == nil,
            weekdays == nil || freq != .daily, month_days == nil || freq == .monthly,
            freq == .yearly || (months == nil && year_weeks == nil && year_days == nil),
            positions == nil || weekdays != nil || month_days != nil || months != nil || year_weeks != nil
                || year_days != nil
        else { finish("Invalid recurrence options for frequency.") }
        var end: EKRecurrenceEnd?
        if let count {
            guard count > 0 else { finish("Invalid count.") }
            end = EKRecurrenceEnd(occurrenceCount: count)
        }
        if let until {
            guard
                let date = timestamp.date(from: until)
                    ?? localDay(until).flatMap({ nextDay($0).addingTimeInterval(-1) })
            else { finish("Invalid recurrence end.") }
            end = EKRecurrenceEnd(end: date)
        }
        let days = weekdays?.map { value -> EKRecurrenceDayOfWeek in
            let limit = freq == .weekly ? 0 : (freq == .monthly ? 5 : 53)
            guard let weekday = EKWeekday(rawValue: value.day), (-limit...limit).contains(value.ordinal)
            else { finish("Invalid weekday or ordinal.") }
            return EKRecurrenceDayOfWeek(weekday, weekNumber: value.ordinal)
        }
        func numbers(_ values: [Int]?, _ limit: Int, positive: Bool = false) -> [NSNumber]? {
            guard let values else { return nil }
            guard !values.isEmpty, values.allSatisfy({ $0 != 0 && $0 <= limit && $0 >= (positive ? 1 : -limit) })
            else { finish("Invalid recurrence selector.") }
            return values.map { NSNumber(value: $0) }
        }
        return EKRecurrenceRule(
            recurrenceWith: freq, interval: interval, daysOfTheWeek: days,
            daysOfTheMonth: numbers(month_days, 31), monthsOfTheYear: numbers(months, 12, positive: true),
            weeksOfTheYear: numbers(year_weeks, 53), daysOfTheYear: numbers(year_days, 366),
            setPositions: numbers(positions, 366), end: end)
    }
}

func describeRule(_ rule: EKRecurrenceRule) -> JSON {
    var result: JSON = ["interval": rule.interval]
    result["frequency"] = frequencies.first { $0.value == rule.frequency }?.key
    result["weekdays"] = rule.daysOfTheWeek?.map { ["day": $0.dayOfTheWeek.rawValue, "ordinal": $0.weekNumber] }
    result["month_days"] = rule.daysOfTheMonth
    result["months"] = rule.monthsOfTheYear
    result["year_days"] = rule.daysOfTheYear
    result["year_weeks"] = rule.weeksOfTheYear
    result["positions"] = rule.setPositions
    if let end = rule.recurrenceEnd {
        if let date = end.endDate {
            result["until"] = timestamp.string(from: date)
        } else {
            result["count"] = end.occurrenceCount
        }
    }
    return result
}

func nextDay(_ date: Date) -> Date { calendar.date(byAdding: .day, value: 1, to: date)! }

// Some providers end an all-day event at 23:59:59 instead of the next midnight.
func exclusiveEnd(_ event: EKEvent) -> Date {
    guard event.isAllDay else { return event.endDate }
    let midnight = calendar.startOfDay(for: event.endDate)
    if midnight == event.endDate && midnight > event.startDate { return midnight }
    return calendar.date(byAdding: .day, value: 1, to: midnight)!
}

func identifier(_ event: EKEvent) -> String {
    // Recurring occurrences share a calendar item identifier.
    "\(event.calendarItemIdentifier):\(event.startDate.timeIntervalSince1970)"
}

func localDay(_ value: String) -> Date? {
    guard let date = day.date(from: value), day.string(from: date) == value else { return nil }
    return date
}

func applyChanges(_ request: Request, to event: EKEvent, dayOffset: Int) {
    if let title = request.title { event.title = title }
    guard request.start != nil || request.end != nil else { return }
    let allDay = localDay(request.start ?? request.end!) != nil
    func parse(_ value: String?, existing: Date?) -> Date? {
        guard let value else { return event.isAllDay == allDay ? existing : nil }
        let date = allDay ? localDay(value) : timestamp.date(from: value)
        return date.flatMap { calendar.date(byAdding: .day, value: dayOffset, to: $0) }
    }
    guard let start = parse(request.start, existing: event.startDate),
        let end = parse(request.end, existing: event.endDate == nil ? nil : exclusiveEnd(event)), start < end
    else {
        finish("Invalid time range. Use two ordered dates or ISO timestamps with seconds and offset.")
    }
    event.isAllDay = allDay
    event.startDate = start
    // macOS EventKit includes the day containing the supplied all-day end.
    event.endDate = allDay ? end.addingTimeInterval(-1) : end
}

let store = EKEventStore()
let input = CommandLine.arguments.last == "--request" ? FileHandle.standardInput.readDataToEndOfFile() : Data()
let decoded = try? JSONDecoder().decode(Request.self, from: input)
let entity: EKEntityType = decoded?.kind == "reminder" ? .reminder : .event
let status = EKEventStore.authorizationStatus(for: entity)
if CommandLine.arguments.last == "--status" {
    finish(status == .fullAccess ? "authorized" : status == .notDetermined ? "not determined" : "no read access")
}
guard decoded != nil || CommandLine.arguments.last == "--check" else { finish("Invalid calendar request.") }
if status != .fullAccess {
    let granted =
        entity == .event
        ? try? await store.requestFullAccessToEvents() : try? await store.requestFullAccessToReminders()
    guard granted == true else {
        finish("Full Access required for " + (entity == .event ? "Calendars." : "Reminders."))
    }
}
if CommandLine.arguments.last == "--check" { finish("connected") }

guard let request = decoded else { finish("Invalid calendar request.") }
let calendars = store.calendars(for: entity)
let defaultCalendar = entity == .event ? store.defaultCalendarForNewEvents : store.defaultCalendarForNewReminders()

func lookup(_ key: String) -> EKCalendar {
    if let match = calendars.first(where: { $0.calendarIdentifier == key }) { return match }
    let matches = calendars.filter { $0.title == key }
    guard matches.count == 1 else { finish("Calendar name missing or ambiguous. Use its ID.") }
    return matches[0]
}

func target() -> EKCalendar {
    guard let c = request.calendar.map(lookup) ?? defaultCalendar, c.allowsContentModifications else {
        finish("No writable target calendar.")
    }
    return c
}

func describeCalendar(_ c: EKCalendar) -> JSON {
    var info: JSON = [
        "calendar_id": c.calendarIdentifier, "title": c.title, "default": c == defaultCalendar,
        "writable": c.allowsContentModifications, "immutable": c.isImmutable, "subscribed": c.isSubscribed,
        "availabilityMask": c.supportedEventAvailabilities.rawValue,
    ]
    info["source_id"] = c.source?.sourceIdentifier
    info["source"] = c.source?.title
    if let color = c.color?.usingColorSpace(.sRGB) {
        let rgb = [color.redComponent, color.greenComponent, color.blueComponent].map { Int(($0 * 255).rounded()) }
        info["color"] = String(format: "#%02X%02X%02X", rgb[0], rgb[1], rgb[2])
    }
    return info
}

func manageCalendar() throws -> Never {
    if request.action == .calendarList {
        let sources: [JSON] = store.sources.map {
            [
                "source_id": $0.sourceIdentifier, "title": $0.title,
                "type": $0.sourceType.rawValue, "delegate": $0.isDelegate,
            ]
        }
        try output(["calendars": calendars.map(describeCalendar), "sources": sources])
    }
    let c: EKCalendar
    if request.action == .calendarCreate {
        guard request.title != nil else { finish("Missing calendar title.") }
        c = EKCalendar(for: entity, eventStore: store)
        let source = request.source_id.map { store.source(withIdentifier: $0) } ?? defaultCalendar?.source
        guard let source else { finish("Choose an available source ID.") }
        c.source = source
    } else {
        guard let match = calendars.first(where: { $0.calendarIdentifier == request.calendar }), !match.isImmutable
        else { finish("No editable calendar with this ID.") }
        c = match
        if request.action == .calendarDelete {
            try store.removeCalendar(c, commit: true)
            finish("Calendar deleted.")
        }
        guard request.title != nil || request.color != nil else { finish("No changes specified.") }
    }
    if let title = request.title { c.title = title }
    if let color = request.color {
        guard color.count == 7, color.first == "#", let hex = UInt32(color.dropFirst(), radix: 16) else {
            finish("Expected #RRGGBB.")
        }
        c.color = NSColor(
            srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat((hex >> 8) & 255) / 255, blue: CGFloat(hex & 255) / 255,
            alpha: 1)
    }
    try store.saveCalendar(c, commit: true)
    try output(describeCalendar(c))
}

func applyDetails(_ d: Details, to item: EKCalendarItem) {
    if let notes = d.notes { item.notes = notes.isEmpty ? nil : notes }
    if let location = d.location { item.location = location.isEmpty ? nil : location }
    if let url = d.url {
        let value = URL(string: url)
        guard url.isEmpty || value?.scheme != nil else { finish("Invalid URL.") }
        item.url = url.isEmpty ? nil : value
    }
    if let zone = d.timezone {
        let tz = TimeZone(identifier: zone)
        guard zone.isEmpty || tz != nil else { finish("Unknown timezone.") }
        item.timeZone = tz
    }
    if let alarms = d.alarms { item.alarms = alarms.map { $0.make() } }
    if let rules = d.recurrence { item.recurrenceRules = rules.map { $0.make() } }
}

func describeItem(_ item: EKCalendarItem) -> JSON {
    var result: JSON = [
        "title": item.title ?? "", "calendar": item.calendar.title, "calendar_id": item.calendar.calendarIdentifier,
    ]
    result["location"] = item.location
    result["notes"] = item.notes
    result["url"] = item.url?.absoluteString
    result["timezone"] = item.timeZone?.identifier
    result["alarms"] = item.alarms?.map(describeAlarm)
    result["recurrence"] = item.recurrenceRules?.map(describeRule)
    result["modified"] = item.lastModifiedDate.map(timestamp.string)
    result["created"] = item.creationDate.map(timestamp.string)
    return result
}

func components(_ value: String, zone: TimeZone?) -> DateComponents? {
    if value.isEmpty { return nil }
    let allDay = localDay(value)
    guard let date = allDay ?? timestamp.date(from: value) else { finish("Invalid reminder date.") }
    var cal = calendar
    if let zone, allDay == nil { cal.timeZone = zone }
    var fields: Set<Calendar.Component> = [.year, .month, .day]
    if allDay == nil { fields.formUnion([.hour, .minute, .second]) }
    var parts = cal.dateComponents(fields, from: date)
    parts.calendar = cal
    parts.timeZone = allDay == nil ? zone : nil
    return parts
}

func describeDate(_ parts: DateComponents?) -> String? {
    guard let parts, let date = calendar.date(from: parts) else { return nil }
    return parts.hour == nil ? day.string(from: date) : timestamp.string(from: date)
}

func describeReminder(_ r: EKReminder) -> JSON {
    var info = describeItem(r)
    info["reminder_id"] = r.calendarItemIdentifier
    info["completed"] = r.isCompleted
    info["completed_at"] = r.completionDate.map(timestamp.string)
    info["priority"] = r.priority
    info["start"] = describeDate(r.startDateComponents)
    info["due"] = describeDate(r.dueDateComponents)
    return info
}

@MainActor func manageReminders() async throws -> Never {
    if request.action == .reminderList {
        let selected = request.calendar.map { [lookup($0)] }
        let predicate = store.predicateForReminders(in: selected)
        let items: [EKReminder]? = await withCheckedContinuation { continuation in
            store.fetchReminders(matching: predicate) { continuation.resume(returning: $0) }
        }
        guard let items else { finish("Could not fetch reminders.") }
        let from = request.day.flatMap(localDay)
        let until = request.through_day.flatMap(localDay).map(nextDay)
        let matches = items.filter { r in
            if let done = request.completed, done != r.isCompleted { return false }
            if from == nil && until == nil { return true }
            guard let parts = r.dueDateComponents, let date = calendar.date(from: parts) else { return false }
            return date >= (from ?? .distantPast) && date < (until ?? .distantFuture)
        }
        try output(matches.map(describeReminder))
    }
    let r: EKReminder
    if request.action == .reminderCreate {
        guard request.title != nil else { finish("Missing title.") }
        r = EKReminder(eventStore: store)
        r.calendar = target()
    } else {
        guard let id = request.reminder_id, let item = store.calendarItem(withIdentifier: id) as? EKReminder,
            item.calendar.allowsContentModifications
        else { finish("No writable reminder with this ID.") }
        r = item
        if request.action == .reminderDelete {
            try store.remove(r, commit: true)
            finish("Reminder deleted.")
        }
        if request.calendar != nil { r.calendar = target() }
    }
    if let title = request.title { r.title = title }
    if let d = request.details {
        if let start = d.start {
            r.startDateComponents = components(
                start, zone: d.timezone.flatMap(TimeZone.init(identifier:)) ?? r.timeZone)
        }
        if let due = d.due {
            r.dueDateComponents = components(due, zone: d.timezone.flatMap(TimeZone.init(identifier:)) ?? r.timeZone)
        }
        if let priority = d.priority { r.priority = priority }
        if let done = d.completed { r.isCompleted = done }
        if let value = d.completed_at {
            guard let date = timestamp.date(from: value), d.completed != false else {
                finish("Invalid completion date.")
            }
            r.completionDate = date
        }
        applyDetails(d, to: r)
    }
    try store.save(r, commit: true)
    try output(describeReminder(r))
}

let availability: [String: EKEventAvailability] = [
    "free": .free, "busy": .busy, "tentative": .tentative, "unavailable": .unavailable,
]
func participant(_ person: EKParticipant) -> JSON {
    let statuses = ["unknown", "pending", "accepted", "declined", "tentative", "delegated", "completed", "inProcess"]
    let roles = ["unknown", "required", "optional", "chair", "nonParticipant"]
    let types = ["unknown", "person", "room", "resource", "group"]
    func label(_ values: [String], _ index: Int) -> String {
        values.indices.contains(index) ? values[index] : "unknown"
    }
    return [
        "name": person.name ?? "", "url": person.url.absoluteString, "currentUser": person.isCurrentUser,
        "status": label(statuses, person.participantStatus.rawValue),
        "role": label(roles, person.participantRole.rawValue),
        "type": label(types, person.participantType.rawValue),
    ]
}

func describeEvent(_ event: EKEvent) -> JSON {
    var info: JSON = [
        "event_id": identifier(event), "calendar": event.calendar.title,
        "calendar_id": event.calendar.calendarIdentifier,
        "title": event.title ?? "", "allDay": event.isAllDay, "recurring": event.hasRecurrenceRules || event.isDetached,
        "detached": event.isDetached,
        "availability": availability.first { $0.value == event.availability }?.key ?? "unsupported",
        "start": event.isAllDay ? day.string(from: event.startDate) : timestamp.string(from: event.startDate),
        "end": event.isAllDay ? day.string(from: exclusiveEnd(event)) : timestamp.string(from: event.endDate),
    ]
    if request.view == "details" || request.action != .read {
        info.merge(describeItem(event)) { a, _ in a }
        info["place"] = event.structuredLocation.map(describePlace)
        info["attendees"] = event.attendees?.map(participant)
        info["organizer"] = event.organizer.map(participant)
        info["status"] = event.status.rawValue
        info["birthdayContactIdentifier"] = event.birthdayContactIdentifier
        info["occurrence"] = event.occurrenceDate.map(timestamp.string)
    }
    return info
}

func gaps(_ events: [EKEvent], from start: Date, to end: Date) -> [JSON] {
    var cursor = start
    var result: [JSON] = []
    func append(_ date: Date) {
        if date > cursor {
            result.append(["start": timestamp.string(from: cursor), "end": timestamp.string(from: date)])
        }
    }
    for event in events
    where event.availability != .free
        && event.attendees?.first(where: { $0.isCurrentUser })?.participantStatus != .declined
    {
        append(event.startDate)
        cursor = max(cursor, exclusiveEnd(event))
    }
    append(end)
    return result
}

func eventsInRange() throws -> [EKEvent] {
    guard let start = localDay(request.day ?? ""),
        let last = localDay(request.through_day ?? request.day ?? ""), start <= last
    else { finish("Invalid day range.") }
    let end = nextDay(last)
    let selected = request.calendars?.map(lookup)
    if selected?.isEmpty == true { finish("Specify calendars or omit the filter.") }
    var cursor = start
    var events: [EKEvent] = []
    // EventKit silently truncates queries beyond four years.
    while cursor < end {
        let boundary = min(calendar.date(byAdding: .year, value: 4, to: cursor)!, end)
        let predicate = store.predicateForEvents(withStart: cursor, end: boundary, calendars: selected)
        events += store.events(matching: predicate).filter {
            $0.status != .canceled && $0.startDate < boundary && exclusiveEnd($0) > cursor
                && (cursor == start || $0.startDate >= cursor)
        }
        cursor = boundary
    }
    events.sort { $0.startDate < $1.startDate }
    if request.action == .read {
        if request.view == "free" { try output(gaps(events, from: start, to: end)) }
        try output(events.map(describeEvent))
    }
    return events
}

do {
    switch request.action {
    case .calendarList, .calendarCreate, .calendarUpdate, .calendarDelete: try manageCalendar()
    case .reminderList, .reminderCreate, .reminderUpdate, .reminderDelete: try await manageReminders()
    default: break
    }
    let event: EKEvent
    var dayOffset = 0
    let series = request.action == .updateSeries || request.action == .deleteSeries
    let future = request.action == .updateFuture || request.action == .deleteFuture
    if request.action == .create {
        guard request.title != nil, request.start != nil, request.end != nil else { finish("Missing fields.") }
        event = EKEvent(eventStore: store)
        event.calendar = target()
    } else {
        let events = try eventsInRange()
        let matches = events.filter { identifier($0) == request.event_id }
        guard matches.count == 1 else { finish("Occurrence missing or ambiguous. Read events again.") }
        let selected = matches[0]
        if series {
            // EventKit applies futureEvents from the supplied occurrence, including it.
            guard let first = store.calendarItem(withIdentifier: selected.calendarItemIdentifier) as? EKEvent,
                first.hasRecurrenceRules, !first.isDetached
            else {
                finish("Cannot resolve the series. Select a regular occurrence of a recurring event.")
            }
            event = first
            let anchor = selected.occurrenceDate ?? selected.startDate!
            dayOffset = calendar.dateComponents(
                [.day], from: calendar.startOfDay(for: anchor),
                to: calendar.startOfDay(for: first.startDate)
            ).day!
        } else {
            event = selected
        }
    }
    guard event.calendar.allowsContentModifications else { finish("Calendar is read-only.") }
    if future && (!event.hasRecurrenceRules || event.isDetached) { finish("Select a regular recurring occurrence.") }
    let span: EKSpan = series || future ? .futureEvents : .thisEvent
    if request.action == .delete || request.action == .deleteSeries || request.action == .deleteFuture {
        // EventKit can ignore thisEvent on a split series reduced to a single occurrence.
        let onlyOccurrence =
            event.recurrenceRules?.count == 1 && event.recurrenceRules?.first?.recurrenceEnd?.occurrenceCount == 1
        try store.remove(event, span: onlyOccurrence && !event.isDetached ? .futureEvents : span)
        finish(series ? "Series deleted." : future ? "Selected and future events deleted." : "Deleted.")
    }
    guard
        request.title != nil || request.start != nil || request.end != nil || request.details != nil
            || request.calendar != nil
    else { finish("No changes specified.") }
    if request.calendar != nil && request.action != .create { event.calendar = target() }
    applyChanges(request, to: event, dayOffset: dayOffset)
    if let d = request.details {
        if d.recurrence != nil && (event.hasRecurrenceRules || event.isDetached) && span == .thisEvent {
            finish("Choose future or series to edit a recurrence rule.")
        }
        applyDetails(d, to: event)
        if let place = d.place { event.structuredLocation = place.make() }
        if let value = d.availability {
            guard let choice = availability[value] else { finish("Invalid availability.") }
            event.availability = choice
        }
    }
    try store.save(event, span: span)
    try output(describeEvent(event))
} catch {
    finish("Calendar operation failed: \(error.localizedDescription)")
}
