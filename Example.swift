import Foundation
import CoreML

// MARK: - Load move index → UCI lookup (shared across all 4 models)

let movesURL = Bundle.main.url(forResource: "maia3_moves", withExtension: "json")!
let moves = try! JSONDecoder().decode([String].self, from: Data(contentsOf: movesURL))

// MARK: - Load a model (swap filename for 3m-ablation / 5m / 23m / 79m)

let config = MLModelConfiguration()
config.computeUnits = .all

let modelURL = Bundle.main.url(forResource: "maia3-5m-fp16", withExtension: "mlpackage")!
let compiledURL = try! MLModel.compileModel(at: modelURL)
let model = try! MLModel(contentsOf: compiledURL, configuration: config)

// MARK: - Mirror a move for Black (Maia-3 treats side-to-move as White internally)
// Verify this against known positions before relying on it in production.

func mirrorMove(_ move: String) -> String {
    var chars = Array(move)
    chars[1] = Character(String(9 - Int(String(chars[1]))!))
    chars[3] = Character(String(9 - Int(String(chars[3]))!))
    return String(chars)
}

// MARK: - Filter to legal moves and sample (not just argmax)

func sampleMove(logits: MLMultiArray, moves: [String], legalMoves: Set<String>, isBlack: Bool) -> String? {
    let candidates = moves.indices.compactMap { i -> (move: String, score: Double)? in
        let move = isBlack ? mirrorMove(moves[i]) : moves[i]
        guard legalMoves.contains(move) else { return nil }
        return (move, logits[i].doubleValue)
    }
    guard let maxScore = candidates.map(\.score).max() else { return nil }
    let weights = candidates.map { exp($0.score - maxScore) }
    var random = Double.random(in: 0..<weights.reduce(0, +))
    for (i, weight) in weights.enumerated() {
        random -= weight
        if random <= 0 { return candidates[i].move }
    }
    return candidates.last?.move
}

// MARK: - Run a prediction
// NOTE: input/output feature names below are placeholders — confirm the real
// names with `model.modelDescription` (Swift) or coremltools (Python, see README)
// and update this before using it for real.

// let input = try! MLDictionaryFeatureProvider(dictionary: [
//     "board_history": boardHistoryTensor,
//     "elo_self": selfEloTensor,
//     "elo_opponent": oppoEloTensor
// ])
// let output = try! model.prediction(from: input)
// let logits = output.featureValue(for: "move_logits")!.multiArrayValue!
// let bestMove = sampleMove(logits: logits, moves: moves, legalMoves: yourLegalMoves, isBlack: false)
