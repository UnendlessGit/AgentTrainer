import ATCore
import Foundation
import MLX
import MLXNN
import MLXRandom

extension PolicyModel {
    /// Casts every parameter (and BatchNorm statistic) to `dtype`, e.g. bf16 for inference. Frozen
    /// pretrained eyes stay in fp32, as the training cache encodes them, so Run sees the same features.
    public func convert(to dtype: DType) {
        let p = parameters().flattened().map { ($0.0, $0.1.dtype.isFloatingPoint && !$0.0.hasPrefix("eyes.encoder.") ? $0.1.asType(dtype) : $0.1) }
        update(parameters: ModuleParameters.unflattened(p))
        eval(self)
    }

    /// Replaces every Linear in the backbone and decoder with an 8-bit quantized version (inference only).
    public func quantizeForInference(bits: Int = 8, groupSize: Int = 64) {
        quantize(model: self, groupSize: groupSize, bits: bits) { path, module in
            guard let linear = module as? Linear, linear.weight.dim(1) % groupSize == 0 else { return false }
            return path.hasPrefix("backbone") || path.hasPrefix("decoder")
        }
        eval(self)
    }

    public static func randomFrames(_ n: Int, size: Int) -> MLXArray { randomFrames(n, width: size, height: size) }

    /// `[n, height, width, 3]` uint8 blocky noise (16-pixel blocks, cut to size).
    public static func randomFrames(_ n: Int, width: Int, height: Int) -> MLXArray {
        let low = MLXRandom.randInt(low: 0, high: 256, [n, (height + 15) / 16, (width + 15) / 16, 3]).asType(.float32)
        let up = repeated(repeated(low, count: 16, axis: 1), count: 16, axis: 2)
        return up[0..., 0 ..< height, 0 ..< width, 0...].asType(.uint8)
    }

    /// Random frames the shape `architecture` takes.
    public static func randomFrames(_ n: Int, for a: PolicyArchitecture) -> MLXArray { randomFrames(n, width: a.frameWidth, height: a.frameHeight) }
}
