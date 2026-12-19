import EventKit
import Foundation

let status = EKEventStore.authorizationStatus(for: .event)
if CommandLine.arguments.last == "--status" {
    switch status {
    case .fullAccess: print("authorized")
    case .notDetermined: print("not determined")
    default: print("no read access")
    }
    exit(0)
}

func accessDenied() -> Never {
    FileHandle.standardError.write(Data("Calendar full access unavailable for this host application.\n".utf8))
    exit(3)
}

let store = EKEventStore()
if status == .notDetermined || status == .writeOnly {
    guard (try? await store.requestFullAccessToEvents()) == true else { accessDenied() }
} else if status != .fullAccess {
    accessDenied()
}

if CommandLine.arguments.last == "--check" {
    _ = store.calendars(for: .event)
    print("connected")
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
    enum Action: String, Decodable { case read, create, update, delete, updateSeries, deleteSeries }
    let action: Action
    let day, through_day, event_id, title, start, end, calendar: String?
}

// Some providers end an all-day event at 23:59:59 instead of the next midnight.
func exclusiveEnd(_ event: EKEvent) -> Date {
    guard event.isAllDay else { return event.endDate }
    let midnight = calendar.startOfDay(for: event.endDate)
    if midnight == event.endDate && midnight > event.startDate { return midnight }
    return calendar.date(byAdding: .day, value: 1, to: midnight)!
}

struct Appointment: Encodable {
    let event_id, calendar, title, start, end: String
    let allDay, recurring, detached: Bool

    init(_ event: EKEvent) {
        event_id = identifier(event)
        calendar = event.calendar.title
        title = event.title ?? ""
        recurring = event.hasRecurrenceRules || event.isDetached
        detached = event.isDetached
        allDay = event.isAllDay
        start = allDay ? day.string(from: event.startDate) : timestamp.string(from: event.startDate)
        end = allDay ? day.string(from: exclusiveEnd(event)) : timestamp.string(from: event.endDate)
    }
}

func identifier(_ event: EKEvent) -> String {
    // Recurring occurrences share a calendar item identifier.
    "\(event.calendarItemIdentifier):\(event.startDate.timeIntervalSince1970)"
}

func finish(_ message: String) -> Never {
    FileHandle.standardOutput.write(Data(message.utf8))
    exit(0)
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
          let end = parse(request.end, existing: event.endDate == nil ? nil : exclusiveEnd(event)), start < end else {
        finish("Invalid time range. Use two ordered dates or ISO timestamps with seconds and offset.")
    }
    event.isAllDay = allDay
    event.startDate = start
    // macOS EventKit includes the day containing the supplied all-day end.
    event.endDate = allDay ? end.addingTimeInterval(-1) : end
}

guard CommandLine.arguments.last == "--request",
      let request = try? JSONDecoder().decode(Request.self, from: FileHandle.standardInput.readDataToEndOfFile())
else { finish("Invalid calendar request.") }

do {
    let event: EKEvent
    var dayOffset = 0
    let series = request.action == .updateSeries || request.action == .deleteSeries
    if request.action == .create {
        guard request.title != nil, request.start != nil, request.end != nil else { finish("Missing fields.") }
        event = EKEvent(eventStore: store)
        if let name = request.calendar {
            let matches = store.calendars(for: .event).filter { $0.title == name }
            guard matches.count == 1 else { finish("Calendar name missing or ambiguous.") }
            event.calendar = matches[0]
        } else {
            guard let target = store.defaultCalendarForNewEvents else { finish("No default calendar.") }
            event.calendar = target
        }
    } else {
        guard let start = localDay(request.day ?? ""),
              let last = localDay(request.through_day ?? request.day ?? ""), start <= last,
              let end = calendar.date(byAdding: .day, value: 1, to: last) else { finish("Invalid day range.") }
        let predicate = store.predicateForEvents(withStart: start, end: end, calendars: nil)
        let events = store.events(matching: predicate)
            .filter { $0.status != .canceled && $0.startDate < end && exclusiveEnd($0) > start }
        if request.action == .read {
            let items = events.sorted { $0.startDate < $1.startDate }.map(Appointment.init)
            FileHandle.standardOutput.write(try JSONEncoder().encode(items))
            exit(0)
        }
        let matches = events.filter { identifier($0) == request.event_id }
        guard matches.count == 1 else { finish("Occurrence missing or ambiguous. Read events again.") }
        let selected = matches[0]
        if series {
            // EventKit applies futureEvents from the supplied occurrence, including it.
            guard let first = store.calendarItem(withIdentifier: selected.calendarItemIdentifier) as? EKEvent,
                  first.hasRecurrenceRules, !first.isDetached else {
                finish("Cannot resolve the series. Select a regular occurrence of a recurring event.")
            }
            event = first
            let anchor = selected.occurrenceDate ?? selected.startDate!
            dayOffset = calendar.dateComponents([.day], from: calendar.startOfDay(for: anchor),
                                                to: calendar.startOfDay(for: first.startDate)).day!
        } else {
            event = selected
        }
    }
    guard event.calendar.allowsContentModifications else { finish("Calendar is read-only.") }
    let span: EKSpan = series ? .futureEvents : .thisEvent
    if request.action == .delete || request.action == .deleteSeries {
        try store.remove(event, span: span)
        finish(series ? "Series deleted." : "Deleted.")
    }
    guard request.title != nil || request.start != nil || request.end != nil else { finish("No changes specified.") }
    applyChanges(request, to: event, dayOffset: dayOffset)
    try store.save(event, span: span)
    FileHandle.standardOutput.write(try JSONEncoder().encode(Appointment(event)))
} catch {
    finish("Calendar operation failed: \(error.localizedDescription)")
}
