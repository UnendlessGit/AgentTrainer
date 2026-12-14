import ATCore
import ATModel
import Foundation
import MLX

enum ViTCommands {
    /// atctl vit-parity --encoder dinov2Small --size 224 --ref <prefix>  (prefix.rgb + prefix.safetensors from ref.py)
    static func parity(_ args: [String]) throws {
        let o = Options(args)
        guard let kind = o.value("--encoder").flatMap(VisionEncoderKind.init(rawValue:)), kind.isViT else { throw CLIError("--encoder dinov2Small|dinov2Base|dinov3Small") }
        let size = o.int("--size", 224), prefix = o.value("--ref") ?? "ref"
        let eyes = try ViTEyes.standalone(kind: kind, frameSize: size, pretrainedRoot: AppPaths.standard.pretrainedRoot)
        let rgb = try Data(contentsOf: URL(fileURLWithPath: prefix + ".rgb"))
        let out = eyes.encode(MLXArray(rgb, [1, size, size, 3], dtype: .uint8)).asType(.float32)
        let ref = try loadArrays(url: URL(fileURLWithPath: prefix + ".safetensors"))["hidden"]!
        let n = min(out.dim(1), ref.dim(1))
        let d = abs(out[0..., 0 ..< n, 0...] - ref[0..., 0 ..< n, 0...])
        print(String(format: "%@ at %d: tokens %d vs %d · max |diff| %.2e · mean |diff| %.2e · mean |ref| %.3f",
                     kind.rawValue, size, out.dim(1), ref.dim(1), d.max().item(Float.self), d.mean().item(Float.self), abs(ref).mean().item(Float.self)))
    }

    /// atctl vit-bench --encoder dinov2Small --size 224 [--steps 200]: frozen-encoder latency for one frame.
    static func bench(_ args: [String]) throws {
        let o = Options(args)
        guard let kind = o.value("--encoder").flatMap(VisionEncoderKind.init(rawValue:)), kind.isViT else { throw CLIError("--encoder dinov2Small|dinov2Base|dinov3Small") }
        let size = o.int("--size", 224), steps = o.int("--steps", 200)
        let eyes = try ViTEyes.standalone(kind: kind, frameSize: size, pretrainedRoot: AppPaths.standard.pretrainedRoot)
        if o.flag("--bf16") { eyes.castEncoder(to: .bfloat16) }
        let f = compile { a in [eyes.features(a[0])] }
        let frame = MLXArray.zeros([1, size, size, 3], dtype: .uint8)
        for _ in 0 ..< 20 { eval(f([frame])) }
        var times: [Double] = []
        for _ in 0 ..< steps { let t = Date(); eval(f([frame])); times.append(Date().timeIntervalSince(t) * 1000) }
        times.sort()
        print(String(format: "%@ %d×%d%@: median %.2f ms · p90 %.2f ms", kind.rawValue, size, size, o.flag("--bf16") ? " bf16" : "", times[steps / 2], times[steps * 9 / 10]))
    }
}
