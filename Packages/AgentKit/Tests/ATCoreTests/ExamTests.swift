@testable import ATCore
import Foundation
import XCTest

final class ExamTests: XCTestCase {
    func record(_ scores: [(Double, Double, Double)], kind: ExamKind = .arena(mode: "drive")) -> ExamRecord {
        var r = ExamRecord(modelID: UUID(), modelName: "M", checkpoint: "best", checkpointStep: 100, kind: kind, settings: ExamSettings())
        r.episodes = scores.enumerated().map { i, s in
            ExamEpisode(seed: UInt64(i), score: s.0, failures: i, expertScore: s.1, randomScore: s.2, steps: 1800, seconds: 60)
        }
        return r
    }

    func testStatistics() {
        let r = record([(30, 60, 0), (45, 60, 15), (60, 60, 0)])
        XCTAssertEqual(r.meanScore, 45, accuracy: 1e-9)
        XCTAssertEqual(r.meanFailures, 1, accuracy: 1e-9)
        // relative: 0.5, 0.666…, 1.0
        XCTAssertEqual(r.relativeToExpert!, (0.5 + 2.0 / 3 + 1) / 3, accuracy: 1e-9)
        XCTAssertEqual(r.scoreStandardError, 15 / 3.0.squareRoot(), accuracy: 1e-9)
        XCTAssertEqual(r.headline!, r.relativeToExpert!, accuracy: 1e-12)
        // expert no better than random: no relative score for that episode
        XCTAssertNil(ExamEpisode(score: 1, failures: 0, expertScore: 2, randomScore: 2, steps: 1, seconds: 1).relativeToExpert)
    }

    func testGameSuccessRateAndKeys() {
        var r = ExamRecord(modelID: UUID(), modelName: "M", checkpoint: "c", checkpointStep: nil, kind: .game(name: "Pad Trainer"), settings: ExamSettings())
        r.episodes = [ExamEpisode(score: 3, failures: 0, steps: 10, seconds: 1, endReason: "success"),
                      ExamEpisode(score: -1, failures: 1, steps: 10, seconds: 1, endReason: "failure")]
        XCTAssertEqual(r.successRate!, 0.5, accuracy: 1e-9)
        XCTAssertEqual(r.headline!, 1, accuracy: 1e-9)
        XCTAssertEqual(ExamKind.game(name: "Pad Trainer").key, ExamKind.game(name: "pad trainer").key)
        XCTAssertEqual(ExamKind.recordings(folders: ["b", "a"]).key, ExamKind.recordings(folders: ["a", "b"]).key)
        XCTAssertFalse(ExamKind.recordings(folders: []).isClosedLoop)
    }

    func testLogAppendReadRemove() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("exam-\(UUID().uuidString).atmodel")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let a = record([(1, 2, 0)]), b = record([(2, 2, 0)], kind: .recordings(folders: ["Freerunning"]))
        try ExamLog.append(a, model: dir)
        try ExamLog.append(b, model: dir)
        var back = ExamLog.read(model: dir)
        XCTAssertEqual(back.map(\.id), [a.id, b.id])
        var a2 = back[0]; a2.date = a.date   // dates are stored to the second
        XCTAssertEqual(a2, a)
        let lines = try String(contentsOf: dir.appendingPathComponent(ExamLog.file), encoding: .utf8).split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        try ExamLog.remove(a.id, model: dir)
        back = ExamLog.read(model: dir)
        XCTAssertEqual(back.map(\.id), [b.id])
    }

    func testValidationMetricsWithoutNewFieldsStillDecode() throws {
        let old = #"{"step":5,"nll":[1,2,3,4],"perplexity":2,"rce":[1,2,3,4],"keyF1":0.5,"clickF1":0.1,"mouseDirectionAccuracy":0.6,"mouseCorrelation":0.2,"visualReliance":0.3,"clips":3}"#
        let m = try JSONDecoder().decode(ValidationMetrics.self, from: Data(old.utf8))
        XCTAssertNil(m.causality)
        XCTAssertNil(m.loss)
        XCTAssertEqual(m.keyF1, 0.5)
    }

    func testSettingsDecodeWithMissingFields() throws {
        let s = try JSONDecoder().decode(ExamSettings.self, from: Data(#"{"episodes":3}"#.utf8))
        XCTAssertEqual(s.episodes, 3)
        XCTAssertEqual(s.seconds, ExamSettings().seconds)
        XCTAssertFalse(s.useActionHistory)
    }

    func urls(_ folder: String, _ n: Int) -> [URL] {
        (0 ..< n).map { URL(fileURLWithPath: "/lib/\(folder)/rec-\($0).atrec") }
    }

    func testExamRecordingsAreNeverTrainedOn() {
        let a = urls("A", 40), b = urls("B", 25)
        // a model trained on A + B (the split is over both together, as in training)
        let split = TrainingSplit.split(a + b, fraction: 0.1, seed: 0)
        let scoredA = TrainingSplit.examRecordings(folder: a, modelFolders: a + b, fraction: 0.1, seed: 0)
        XCTAssertFalse(scoredA.isEmpty)
        XCTAssertTrue(Set(scoredA).isDisjoint(with: Set(split.train)))
        XCTAssertTrue(Set(scoredA).isSubset(of: Set(a)))
        // a model that never trained on B: B's default held-out share
        let scoredB = TrainingSplit.examRecordings(folder: b, modelFolders: nil, fraction: 0.3, seed: 7)
        XCTAssertEqual(scoredB, TrainingSplit.split(b, fraction: 0.1, seed: 0).validation)
        XCTAssertEqual(scoredB.count, 3)
        // same input, same answer
        XCTAssertEqual(TrainingSplit.split(a, fraction: 0.2, seed: 3).validation, TrainingSplit.split(a.reversed(), fraction: 0.2, seed: 3).validation)
    }
}
