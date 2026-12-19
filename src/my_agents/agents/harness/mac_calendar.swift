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
guard CommandLine.arguments.count == 2,
      let start = day.date(from: CommandLine.arguments[1]),
      let end = calendar.date(byAdding: .day, value: 1, to: start) else { exit(2) }

struct Appointment: Encodable {
    let title: String
    let start: String
    let end: String
    let allDay: Bool
}

let timestamp = ISO8601DateFormatter()
timestamp.timeZone = calendar.timeZone
let predicate = store.predicateForEvents(withStart: start, end: end, calendars: nil)
let events = store.events(matching: predicate)
    .filter { $0.status != .canceled && $0.startDate < end && $0.endDate > start }
    .sorted { $0.startDate < $1.startDate }
    .map { event in
        let from = event.isAllDay ? day.string(from: event.startDate) : timestamp.string(from: event.startDate)
        let to = event.isAllDay ? day.string(from: event.endDate) : timestamp.string(from: event.endDate)
        return Appointment(title: event.title ?? "", start: from, end: to, allDay: event.isAllDay)
    }
FileHandle.standardOutput.write(try JSONEncoder().encode(events))
