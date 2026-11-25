@testable import ATCore
@testable import ATModel
import MLX
import MLXNN
import MLXOptimizers
import XCTest

final class JudgeModelTests: XCTestCase {
    /// The judging part trains (the eye stays frozen), and with actions it learns from them.
    func testLearnsFromActions() {
        let j = JudgeModel(frameSize: 64, context: 4, grayscale: false, actionDim: 3)
        j.stem.freeze()
        let keys = j.trainableParameters().flattened().map(\.0)
        XCTAssertTrue(keys.contains { $0.hasPrefix("act.") }, "the action layer trains: \(keys)")
        XCTAssertFalse(keys.contains { $0.hasPrefix("stem.") }, "the eye is frozen")
        // label = which action feature is on; the picture says nothing
        let x = MLXArray.zeros([96, 4, 2, 2, 112])
        var a: [Float] = [], y: [Int32] = []
        for i in 0 ..< 96 { let c = i % 3; y.append(Int32(c)); for _ in 0 ..< 4 { a += (0 ..< 3).map { $0 == c ? 1 : 0 } } }
        let acts = MLXArray(a, [96, 4, 3]), labels = MLXArray(y)
        let opt = Adam(learningRate: 3e-3)
        func loss(_ m: JudgeModel, _ xs: [MLXArray]) -> [MLXArray] { [crossEntropy(logits: m.logits(xs[0], actions: xs[2]), targets: xs[1], reduction: .mean)] }
        let lg = valueAndGrad(model: j, loss)
        j.train(true)
        for _ in 0 ..< 150 { let (_, g) = lg(j, [x, labels, acts]); opt.update(model: j, gradients: g); eval(j, opt) }
        j.train(false)
        let pred = argMax(j.logits(x, actions: acts), axis: -1).asArray(Int32.self)
        XCTAssertEqual(Float(zip(pred, y).filter { $0 == $1 }.count) / 96, 1, accuracy: 0.02)
    }
}
