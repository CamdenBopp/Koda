import SwiftUI
import KodaJSpace

struct JSpaceExplorerView: View {
    let readout: JSpaceReadout
    let lens: JSpaceLens?
    @State private var mode = "jacobian"
    @State private var selectedID: String?
    @State private var pinned: Int?
    private let accent = Color(red:0.30,green:0.70,blue:0.60)
    private var visible: [JSpaceCell] { readout.cells.filter { $0.kind == mode || $0.kind == "modelOutput" } }
    private var selected: JSpaceCell? { visible.first { $0.id == selectedID } ?? visible.first }
    private var tokens: [JSpaceTokenScore] { readout.cells.first?.tracked ?? [] }
    var body: some View {
        HSplitView {
            VStack(alignment:.leading,spacing:22) {
                Label("KODA",systemImage:"square.stack.3d.up.fill").font(.title2.bold()).foregroundStyle(accent)
                Text("J-space laboratory").font(.headline)
                Text(readout.binding.modelID).font(.caption).textSelection(.enabled)
                Text(lens.map { "\($0.promptCount) calibration prompts · skip first \($0.skipFirst)" } ?? "Calibration metadata unavailable in this copy").font(.caption).foregroundStyle(.secondary)
                Divider()
                Text("READOUT").font(.caption2.bold()).foregroundStyle(.secondary)
                Picker("Lens",selection:$mode) { Text("Fitted Jacobian lens").tag("jacobian"); Text("Ordinary logit lens").tag("ordinaryLogitLens") }.pickerStyle(.radioGroup)
                Text(mode == "jacobian" ? "Transport the post-block residual through the corpus-averaged Jacobian, then apply the model's final decoder.":"Apply the model's final decoder directly to this layer's residual.").font(.caption).foregroundStyle(.secondary)
                Divider()
                Text("PIN A TOKEN").font(.caption2.bold()).foregroundStyle(.secondary)
                Picker("Track full-vocabulary rank",selection:$pinned) {
                    Text("Choose a token").tag(Optional<Int>.none)
                    ForEach(tokens) { token in Text("\(String(reflecting:token.display)) · \(token.tokenID)").tag(Optional(token.tokenID)) }
                }.labelsHidden()
                Text("Ranks include the full vocabulary. Exact ties prefer the lower token ID.").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Label("Read-only",systemImage:"eye").font(.caption).foregroundStyle(accent)
                Text("Float32 model execution\nFinal row: actual model output").font(.caption).foregroundStyle(.secondary)
            }.padding(24).frame(minWidth:205,idealWidth:235,maxWidth:280)
            ScrollView {
                VStack(alignment:.leading,spacing:24) {
                    HStack { Label(mode == "jacobian" ? "FITTED JACOBIAN LENS":"ORDINARY LOGIT LENS · CONTROL",systemImage:"waveform.path").font(.caption.bold()).foregroundStyle(accent); Spacer(); Text("\(readout.positions.count) positions · \(readout.sourceLayers.count) source layers").font(.caption).foregroundStyle(.secondary) }
                    Text("Words across layers").font(.system(size:32,weight:.semibold,design:.rounded))
                    Text(readout.prompt).font(.title3).textSelection(.enabled)
                    Text("Select a cell to inspect ranked vocabulary scores. Pin a token to compare its rank across layers and positions.").font(.callout).foregroundStyle(.secondary)
                    ScrollView(.horizontal) {
                        Grid(alignment:.leading,horizontalSpacing:8,verticalSpacing:8) {
                            GridRow {
                                Text("Layer").font(.caption.bold()).frame(width:72,alignment:.leading)
                                ForEach(readout.positions,id:\.self) { p in VStack(alignment:.leading,spacing:5) { Text("Token \(p)").foregroundStyle(.secondary); Text(String(reflecting:readout.tokenDisplays[p])).lineLimit(1) }.font(.caption).frame(width:105,alignment:.leading) }
                            }
                            ForEach(readout.sourceLayers+[readout.binding.layerCount-1],id:\.self) { layer in
                                GridRow {
                                    VStack(alignment:.leading) { Text("L\(layer)").font(.headline); if layer == readout.binding.layerCount-1 { Text("Actual").font(.caption2).foregroundStyle(.secondary) } }.frame(width:72,alignment:.leading)
                                    ForEach(readout.positions,id:\.self) { p in
                                        if let cell = visible.first(where: { $0.layer == layer && $0.position == p }) {
                                            Button { selectedID = cell.id; if pinned == nil { pinned = cell.top.first?.tokenID } } label: {
                                                VStack(alignment:.leading,spacing:6) {
                                                    Text(String(reflecting:cell.top[0].display)).font(.callout.weight(.medium)).lineLimit(1)
                                                    Text(pinned.flatMap { token in cell.tracked.first { $0.tokenID == token } }.map { "rank \($0.rank)" } ?? "top 1").font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                                                }.frame(width:85,alignment:.leading).padding(10).background(shade(cell),in:RoundedRectangle(cornerRadius:9)).overlay(RoundedRectangle(cornerRadius:9).stroke(selected?.id == cell.id ? accent:.clear,lineWidth:1.5))
                                            }.buttonStyle(.plain).accessibilityLabel("\(cell.kind), layer \(layer), token position \(p), top token \(cell.top[0].display), token ID \(cell.top[0].tokenID)")
                                        }
                                    }
                                }
                            }
                        }.padding(.vertical,4)
                    }
                    if let token = pinned, let item = tokens.first(where: { $0.tokenID == token }) {
                        VStack(alignment:.leading,spacing:12) {
                            Text("Rank of \(String(reflecting:item.display))").font(.headline)
                            Text("Lower ranks indicate a higher score. Color intensity uses a logarithmic rank scale.").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Divider()
                    VStack(alignment:.leading,spacing:8) {
                        Text("Evidence and interpretation").font(.headline)
                        Text("Lens \(readout.lensSHA256.prefix(16))… · post-block to final pre-norm").font(.system(.caption,design:.monospaced)).textSelection(.enabled)
                        Text("Artifact validated on import. Model inference is not rerun by this viewer. Individual token displays can differ from original prompt spans.").font(.caption).foregroundStyle(.secondary)
                        Text("A lens score is a diagnostic readout. It does not establish a discrete concept, causal necessity or consciousness. This fit needs broader corpus and behavioral validation.").font(.caption).foregroundStyle(.secondary)
                    }
                }.padding(28)
            }.frame(minWidth:530)
            VStack(alignment:.leading,spacing:18) {
                if let cell = selected {
                    Text("L\(cell.layer) · token \(cell.position)").font(.title2.bold())
                    Text(cell.kind == "modelOutput" ? "Actual model output":(cell.kind == "jacobian" ? "Fitted Jacobian lens":"Ordinary logit lens")).font(.caption).foregroundStyle(.secondary)
                    Text("Input: "+String(reflecting:readout.tokenDisplays[cell.position])).font(.caption).textSelection(.enabled)
                    Divider()
                    Text("FULL-VOCABULARY RANKING").font(.caption2.bold()).foregroundStyle(.secondary)
                    ForEach(cell.top) { token in
                        HStack(alignment:.top) { Text("\(token.rank)").font(.caption).foregroundStyle(.secondary).frame(width:20); VStack(alignment:.leading,spacing:4) { Text(String(reflecting:token.display)).textSelection(.enabled); Text("ID \(token.tokenID)").font(.caption2).foregroundStyle(.secondary) }; Spacer(); Text(token.score,format:.number.precision(.fractionLength(3))).font(.system(.caption,design:.monospaced)) }
                    }
                    Divider()
                    if let token = pinned, let score = cell.tracked.first(where: { $0.tokenID == token }) { Text("Pinned token rank: \(score.rank) of \(readout.binding.vocabulary)").font(.caption) }
                    Text("Scores are logits, not calibrated confidence.").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
            }.padding(22).frame(minWidth:255,idealWidth:295,maxWidth:340)
        }
        .onAppear { selectedID = visible.first?.id; pinned = selected?.top.first?.tokenID }
        .onChange(of:mode) { selectedID = visible.first?.id }
    }
    private func shade(_ cell: JSpaceCell) -> Color {
        guard let token = pinned, let score = cell.tracked.first(where: { $0.tokenID == token }) else { return .gray.opacity(0.1) }
        return accent.opacity(0.08+0.40/(1+log(Double(score.rank))))
    }
}
