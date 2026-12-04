import Foundation
import Dispatch
import Darwin

/// One owner per CLI process. Mutable callback/signal state is protected by lock;
/// the dispatch handlers only request cancellation, never perform model/file edits.
public final class CommandLineCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var action: (@Sendable () -> Void)?
    private var firstSignal: Int32?
    private var closed = false
    private var sources = [any DispatchSourceSignal]()
    private let restoreHandlers: () -> Void
    public init() {
        let previousINT = Darwin.signal(SIGINT,SIG_IGN)
        let previousTERM = Darwin.signal(SIGTERM,SIG_IGN)
        restoreHandlers = {
            _ = Darwin.signal(SIGINT,previousINT)
            _ = Darwin.signal(SIGTERM,previousTERM)
        }
        for number in [SIGINT,SIGTERM] {
            let source = DispatchSource.makeSignalSource(signal:number,queue:.global(qos:.userInitiated))
            source.setEventHandler { [weak self] in self?.receive(number) }
            sources.append(source); source.resume()
        }
    }
    private func receive(_ number: Int32) {
        lock.lock()
        guard !closed && firstSignal == nil else { lock.unlock(); return }
        firstSignal = number
        let callback = action
        lock.unlock()
        FileHandle.standardError.write(Data("koda: signal \(number); cancellation requested, waiting for the current step to finish.\n".utf8))
        callback?()
    }
    public func onSignal(_ callback: @escaping @Sendable () -> Void) {
        lock.lock(); action = callback
        let pending = firstSignal != nil && !closed
        lock.unlock()
        if pending { callback() }
    }
    public var receivedSignal: Int32? {
        lock.lock(); defer { lock.unlock() }; return firstSignal
    }
    public func close() {
        lock.lock()
        guard !closed else { lock.unlock(); return }
        closed = true; action = nil
        lock.unlock()
        for source in sources { source.setEventHandler {}; source.cancel() }
        restoreHandlers()
    }
    deinit { close() }
}
