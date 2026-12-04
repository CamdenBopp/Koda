import Foundation
import Darwin

// Function typing disambiguates the public C function from Darwin.struct flock.
private let lockStagingFile: @convention(c) (Int32,Int32) -> Int32 = flock

public struct StagingLease: Codable, Sendable {
    public let schemaVersion: Int
    public let identifier: String
    public let kind: String
    public let destination: String
    public let processID: Int32
    public let createdAtUnix: Double
    func validate(identifier expected: String) throws {
        try require(schemaVersion == 1 && identifier == expected && StagingRecovery.validIdentifier(identifier),"Invalid staging lease identity")
        try require(!kind.isEmpty && kind.utf8.count <= 64 && !destination.isEmpty && destination.utf8.count <= 4096 && processID > 0 && createdAtUnix.isFinite && createdAtUnix > 0,"Invalid staging lease metadata")
    }
}
public enum StagingStatus: String, Codable, Sendable { case active, abandoned, missingDirectory, invalid }
public struct StagingEntry: Codable, Sendable {
    public let identifier: String
    public let status: StagingStatus
    public let lease: StagingLease?
    public let diagnostic: String?
}

/// Directory publication with a separate, exclusively locked owner lease. The lease
/// never enters the published directory; a killed process releases its kernel lock.
public final class StagingDirectory {
    public let url: URL
    public let identifier: String
    public let destination: URL
    private let leaseURL: URL
    private let handle: FileHandle
    private var closed = false
    private var createdDirectory = false
    public init(destination: URL, kind: String) throws {
        try Task.checkCancellation()
        try require(destination.isFileURL && !FileManager.default.fileExists(atPath:destination.path),"Staging destination exists or is not a file URL")
        self.destination = destination.standardizedFileURL
        let parent = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at:parent,withIntermediateDirectories:true)
        identifier = ".koda-stage-\(UUID().uuidString)"
        url = parent.appendingPathComponent(identifier)
        leaseURL = parent.appendingPathComponent(identifier+".lease")
        let fd = Darwin.open(leaseURL.path,O_RDWR|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,mode_t(0o600))
        try require(fd >= 0,"Unable to create exclusive staging lease (errno \(errno))")
        handle = FileHandle(fileDescriptor:fd,closeOnDealloc:true)
        do {
            try require(lockStagingFile(fd,LOCK_EX|LOCK_NB) == 0,"Unable to lock staging lease")
            let lease = StagingLease(schemaVersion:1,identifier:identifier,kind:kind,destination:self.destination.path,processID:getpid(),createdAtUnix:Date().timeIntervalSince1970)
            try lease.validate(identifier:identifier)
            let bytes = try JSONArtifact.encode(lease)
            try require(bytes.count <= 8192,"Encoded staging lease exceeds 8 KiB")
            try handle.write(contentsOf:bytes); try handle.synchronize()
            try FileManager.default.createDirectory(at:url,withIntermediateDirectories:false)
            createdDirectory = true
        } catch { cleanup(); throw error }
    }
    public func publish() throws {
        try require(!closed,"Staging directory is closed")
        try Task.checkCancellation()
        try FileManager.default.moveItem(at:url,to:destination)
        createdDirectory = false
        cleanup()
    }
    public func cleanup() {
        guard !closed else { return }; closed = true
        var removed = true
        if createdDirectory {
            do { try FileManager.default.removeItem(at:url) } catch { removed = false }
        }
        // If cleanup failed, retain the now-unlocked lease for explicit recovery.
        if removed { try? FileManager.default.removeItem(at:leaseURL) }
        try? handle.close()
    }
    deinit { cleanup() }
}

public enum StagingRecovery {
    static func validIdentifier(_ name: String) -> Bool {
        let prefix = ".koda-stage-"
        return name.hasPrefix(prefix) && UUID(uuidString:String(name.dropFirst(prefix.count))) != nil
    }
    private static func lease(_ handle: FileHandle, identifier: String) throws -> StagingLease {
        try handle.seek(toOffset:0)
        let bytes = try handle.read(upToCount:8193) ?? Data()
        try require(bytes.count <= 8192,"Staging lease exceeds 8 KiB")
        let metadata = try JSONDecoder().decode(StagingLease.self,from:bytes)
        try metadata.validate(identifier:identifier); return metadata
    }
    private static func directoryStatus(_ url: URL) throws -> StagingStatus {
        guard FileManager.default.fileExists(atPath:url.path) else { return .missingDirectory }
        let values = try url.resourceValues(forKeys:[.isDirectoryKey,.isSymbolicLinkKey])
        return values.isDirectory == true && values.isSymbolicLink != true ? .abandoned : .invalid
    }
    public static func list(in parent: URL) throws -> [StagingEntry] {
        try require(parent.isFileURL,"Staging parent must be a file URL")
        let parent = parent.standardizedFileURL.resolvingSymlinksInPath()
        let files = try FileManager.default.contentsOfDirectory(at:parent,includingPropertiesForKeys:nil)
        return try files.filter { $0.pathExtension == "lease" && validIdentifier($0.deletingPathExtension().lastPathComponent) }.sorted { $0.lastPathComponent < $1.lastPathComponent }.map { file in
            try Task.checkCancellation()
            let id = file.deletingPathExtension().lastPathComponent
            let fd = Darwin.open(file.path,O_RDWR|O_NOFOLLOW|O_CLOEXEC)
            guard fd >= 0 else { return StagingEntry(identifier:id,status:.invalid,lease:nil,diagnostic:"Cannot open lease without following symlinks") }
            let handle = FileHandle(fileDescriptor:fd,closeOnDealloc:true); defer { try? handle.close() }
            let locked = lockStagingFile(fd,LOCK_EX|LOCK_NB) == 0
            let lockError = errno
            if !locked && lockError != EWOULDBLOCK && lockError != EAGAIN {
                return StagingEntry(identifier:id,status:.invalid,lease:nil,diagnostic:"Cannot inspect lease lock (errno \(lockError))")
            }
            do {
                let metadata = try lease(handle,identifier:id)
                return StagingEntry(identifier:id,status:locked ? try directoryStatus(parent.appendingPathComponent(id)) : .active,lease:metadata,diagnostic:nil)
            } catch { return StagingEntry(identifier:id,status:locked ? .invalid : .active,lease:nil,diagnostic:String(describing:error)) }
        }
    }
    /// Move an abandoned directory to a new visible sibling for inspection. Never
    /// promotes it to an accepted run/checkpoint and never touches a locked owner.
    public static func recover(in parent: URL, identifier: String, to destination: URL) throws -> StagingLease {
        try Task.checkCancellation()
        let parent = parent.standardizedFileURL.resolvingSymlinksInPath()
        try require(validIdentifier(identifier),"Invalid staging identifier")
        try require(parent.isFileURL && destination.isFileURL && destination.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath() == parent.standardizedFileURL.resolvingSymlinksInPath() && !destination.lastPathComponent.hasPrefix(".koda-"),"Recovery output must be a new visible sibling of staging")
        try require(!FileManager.default.fileExists(atPath:destination.path),"Recovery destination already exists")
        let leaseURL = parent.appendingPathComponent(identifier+".lease")
        let fd = Darwin.open(leaseURL.path,O_RDWR|O_NOFOLLOW|O_CLOEXEC)
        try require(fd >= 0,"Staging lease is missing or unsafe")
        let handle = FileHandle(fileDescriptor:fd,closeOnDealloc:true); defer { try? handle.close() }
        try require(lockStagingFile(fd,LOCK_EX|LOCK_NB) == 0,"Staging owner is still active or lease cannot be locked")
        let metadata = try lease(handle,identifier:identifier), source = parent.appendingPathComponent(identifier)
        try require(directoryStatus(source) == .abandoned,"Staging directory is missing or unsafe")
        try JSONArtifact.writeNew(metadata,to:source.appendingPathComponent(".koda-recovery-\(UUID().uuidString).json"))
        try Task.checkCancellation()
        try FileManager.default.moveItem(at:source,to:destination)
        try? FileManager.default.removeItem(at:leaseURL)
        return metadata
    }
}
