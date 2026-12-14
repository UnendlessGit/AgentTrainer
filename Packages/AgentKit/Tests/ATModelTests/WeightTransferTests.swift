import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing
@testable import ATModel

/// Starting a model from another one: same-shape weights are copied, per-key rows follow the key
/// names, and parts that don't match start fresh.
@Suite(.serialized) struct WeightTransferTests {
    func saved(_ m: PolicyModel) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("transfer-\(UUID().uuidString).safetensors")
        try m.saveWeights(to: url)
        return url
    }

    @Test func classicKeysFollowTheirNames() throws {
        MLXRandom.seed(1)
        let a = tinyArchitecture()
        let src = ActionSpaceConfig(keys: ["w", "a", "s", "d", "space"])
        let dst = ActionSpaceConfig(keys: ["d", "w", "e"])            // d and w moved, e new, a s space gone
        let from = PolicyModel(architecture: a, actions: src), to = PolicyModel(architecture: a, actions: dst)
        let url = try saved(from)
        defer { try? FileManager.default.removeItem(at: url) }
        let before = to.parameters().flattened().first { $0.0 == "head_key.weight" }!.1
        let r = try to.transferWeights(from: url, source: src)
        #expect(r.remapped >= 3 && r.share > 0.9)
        let p = Dictionary(uniqueKeysWithValues: to.parameters().flattened()), q = Dictionary(uniqueKeysWithValues: from.parameters().flattened())
        // the trunk is copied whole
        for k in ["text_proj.weight", "action_out", "img_pos"] { #expect(abs(p[k]! - q[k]!).max().item(Float.self) < 1e-7, "\(k)") }
        for (k, v) in q where k.hasPrefix("backbone.") { #expect(abs(p[k]! - v).max().item(Float.self) < 1e-7, "\(k)") }
        let ws = q["head_key.weight"]!, wd = p["head_key.weight"]!
        // row 0 = no key; d (dst row 1) = src row 4; w (dst row 2) = src row 1; e (dst row 3) keeps its fresh init
        #expect(abs(wd[0] - ws[0]).max().item(Float.self) < 1e-7)
        #expect(abs(wd[1] - ws[4]).max().item(Float.self) < 1e-7)
        #expect(abs(wd[2] - ws[1]).max().item(Float.self) < 1e-7)
        #expect(abs(wd[3] - before[3]).max().item(Float.self) < 1e-7)
    }

    @Test func plansOutputsFollowTheirNames() throws {
        MLXRandom.seed(2)
        var a = tinyArchitecture()
        a.hands = .plans; a.pastActions = .summary; a.stepRateHz = 20; a.lookRateHz = 10
        let src = ActionSpaceConfig(keys: ["w", "space"]), dst = ActionSpaceConfig(keys: ["space", "w", "q"])
        let from = PolicyModel(architecture: a, actions: src), to = PolicyModel(architecture: a, actions: dst)
        let url = try saved(from)
        defer { try? FileManager.default.removeItem(at: url) }
        try to.transferWeights(from: url, source: src)
        let p = Dictionary(uniqueKeysWithValues: to.parameters().flattened()), q = Dictionary(uniqueKeysWithValues: from.parameters().flattened())
        let bs = q["plan_head.out.bias"]!, bd = p["plan_head.out.bias"]!
        #expect(abs(bd[0] - bs[1]).item(Float.self) < 1e-7)      // space
        #expect(abs(bd[1] - bs[0]).item(Float.self) < 1e-7)      // w
        let nd = dst.planWidth, ns = src.planWidth
        #expect(abs(bd[nd - 1] - bs[ns - 1]).item(Float.self) < 1e-7)   // mouse y stays mouse y
        // the summary input's columns move with the keys too
        let hs = q["plan_history.weight"]!, hd = p["plan_history.weight"]!
        #expect(abs(hd[0..., 1] - hs[0..., 0]).max().item(Float.self) < 1e-7)
    }

    @Test func otherSizesStartFresh() throws {
        var big = tinyArchitecture(); big.width = 192
        let space = ActionSpaceConfig.gameDefault
        let url = try saved(PolicyModel(architecture: big, actions: space))
        defer { try? FileManager.default.removeItem(at: url) }
        let r = try PolicyModel(architecture: tinyArchitecture(), actions: space).transferWeights(from: url, source: space)
        #expect(r.share < 0.5 && r.fresh > 0)
    }
}
