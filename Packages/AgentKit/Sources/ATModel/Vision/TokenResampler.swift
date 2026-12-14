import Foundation
import MLX
import MLXFast
import MLXNN
import MLXRandom

/// Turns the vision stem's feature grid into a few image tokens: each grid cell is projected to
/// the model's width (plus a learned position), then K learned queries attend over the cells
/// (Perceiver / Q-Former style) and pass through a small MLP. The parameter count no longer grows
/// with pixels × width (Pixel2Play's flatten → Linear does), and the backbone gets several tokens
/// that each can say *where* something is.
final class TokenResampler: Module {
    @ModuleInfo var cell: Linear
    @ParameterInfo(key: "grid_pos") var gridPos: MLXArray
    @ParameterInfo var queries: MLXArray
    @ModuleInfo(key: "query_norm") var queryNorm: LayerNorm
    @ModuleInfo var q: Linear
    @ModuleInfo var k: Linear
    @ModuleInfo var v: Linear
    @ModuleInfo var o: Linear
    @ModuleInfo(key: "mlp_norm") var mlpNorm: LayerNorm
    @ModuleInfo var up: Linear
    @ModuleInfo var down: Linear
    let heads: Int, headDim: Int

    init(channels: Int, cells: Int, tokens: Int, width: Int) {
        heads = max(1, width / 64)
        headDim = width / heads
        _cell.wrappedValue = Linear(channels, width)
        _gridPos.wrappedValue = MLXRandom.normal([cells, width]) * 0.02
        _queries.wrappedValue = MLXRandom.normal([tokens, width]) * 0.5
        _queryNorm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-5)
        _q.wrappedValue = Linear(width, width, bias: false)
        _k.wrappedValue = Linear(width, width, bias: false)
        _v.wrappedValue = Linear(width, width, bias: false)
        _o.wrappedValue = Linear(width, width, bias: false)
        _mlpNorm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-5)
        _up.wrappedValue = Linear(width, 2 * width)
        _down.wrappedValue = Linear(2 * width, width)
    }

    /// `[N, cells, C]` features → queries, keys and values, split into heads.
    private func qkv(_ f: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let N = f.dim(0), n = f.dim(1), K = queries.dim(0)
        // No per-cell normalisation: it would make an empty cell look as strong as a busy one.
        let c = cell(f) + gridPos.asType(f.dtype)
        let qs = q(queryNorm(queries.asType(f.dtype))).reshaped(1, K, heads, headDim).transposed(0, 2, 1, 3)
        let ks = k(c).reshaped(N, n, heads, headDim).transposed(0, 2, 1, 3)
        let vs = v(c).reshaped(N, n, heads, headDim).transposed(0, 2, 1, 3)
        return (broadcast(qs, to: [N, heads, K, headDim]), ks, vs)
    }

    /// `[N, cells, C]` → `[N, K, width]`.
    func callAsFunction(_ f: MLXArray) -> MLXArray {
        let N = f.dim(0), K = queries.dim(0), D = heads * headDim
        let (qs, ks, vs) = qkv(f)
        // Plain attention: MLX's fused kernel has no gradient for a handful of queries (its vector
        // path), and at K × cells this is tiny anyway.
        let w = softmax((matmul(qs, ks.transposed(0, 1, 3, 2)) * (1 / Float(headDim).squareRoot())).asType(.float32), axis: -1).asType(vs.dtype)
        let a = matmul(w, vs)
        var x = queries.asType(f.dtype) + o(a.transposed(0, 2, 1, 3).reshaped(N, K, D))
        x = x + down(silu(up(mlpNorm(x))))
        return x
    }

    /// Where the queries look: attention over the cells, averaged over queries and heads (`[N, cells]`).
    func attention(_ f: MLXArray) -> MLXArray {
        let (qs, ks, _) = qkv(f)
        let w = softmax((matmul(qs, ks.transposed(0, 1, 3, 2)) / Float(headDim).squareRoot()).asType(.float32), axis: -1)
        return w.mean(axes: [1, 2])
    }
}

/// Several image tokens the simple way: the stem's grid is cut into g × g regions (K = g²), each
/// region's cells are flattened through one shared linear layer (like Pixel2Play's single token,
/// but per region), plus a learned position per token. Keeps the flatten layer's direct view of
/// every cell, with K× fewer weights than flattening the whole grid. Grids that don't split evenly
/// are padded with zeros.
final class PatchTokenizer: Module {
    @ModuleInfo var proj: Linear
    @ParameterInfo(key: "token_pos") var tokenPos: MLXArray
    let rows: Int, columns: Int, regions: Int, regionRows: Int, regionColumns: Int, channels: Int

    init(channels: Int, rows: Int, columns: Int, tokens: Int, width: Int) {
        let g = max(1, Int(Double(tokens).squareRoot().rounded()))
        self.rows = rows; self.columns = columns; self.channels = channels
        regions = g
        regionRows = (rows + g - 1) / g; regionColumns = (columns + g - 1) / g
        _proj.wrappedValue = Linear(regionRows * regionColumns * channels, width)
        _tokenPos.wrappedValue = MLXRandom.normal([g * g, width]) * 0.02
    }

    convenience init(channels: Int, side: Int, tokens: Int, width: Int) { self.init(channels: channels, rows: side, columns: side, tokens: tokens, width: width) }

    /// `[N, rows × columns × C]` (HWC) → `[N, g², width]` (before the tokenizer's final norm).
    func callAsFunction(_ f: MLXArray) -> MLXArray {
        let N = f.dim(0), g = regions, rr = regionRows, rc = regionColumns, C = channels
        var x = f.reshaped(N, rows, columns, C)
        if g * rr != rows || g * rc != columns {
            x = padded(x, widths: [.init((0, 0)), .init((0, g * rr - rows)), .init((0, g * rc - columns)), .init((0, 0))])
        }
        x = x.reshaped(N, g, rr, g, rc, C).transposed(0, 1, 3, 2, 4, 5).reshaped(N, g * g, rr * rc * C)
        return proj(x) + tokenPos.asType(x.dtype)
    }
}
