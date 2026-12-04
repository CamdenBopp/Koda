import SwiftUI
import UniformTypeIdentifiers
import KodaFeatures
import KodaJSpace
import KodaCore

private enum ExplorerDocument: Sendable { case features(FeatureCatalog,Bool), jspace(JSpaceReadout,JSpaceLens?) }

@MainActor final class ExplorerStore: ObservableObject {
    @Published var catalog: FeatureCatalog?
    @Published var jspace: JSpaceReadout?
    @Published var jspaceLens: JSpaceLens?
    @Published var query = ""
    @Published var source = ""
    @Published var collection: String?
    @Published var selection: FeatureID?
    @Published var error: String?
    @Published var evidence = "Synthetic demonstration"
    private var loadID = UUID()
    var matches: [FeatureRecord] {
        let scope = catalog?.spaces.first { $0.key == source }
        return (try? catalog?.search(query,modelID:scope?.modelID,sourceID:scope?.sourceID,collectionID:collection,limit:4096)) ?? []
    }
    var selected: FeatureRecord? { catalog?.features.first { $0.id == selection } }
    func reconcileSelection() { let visible = matches; if !visible.contains(where: { $0.id == selection }) { selection = visible.first?.id } }
    init() { do { catalog = try FeatureFixtures.demo().catalog; selection = catalog?.features.first?.id } catch { self.error = String(describing:error) } }
    func load(_ url: URL) async {
        let request = UUID(); loadID = request
        let secured = url.startAccessingSecurityScopedResource(); defer { if secured { url.stopAccessingSecurityScopedResource() } }
        do {
            let flags = try url.resourceValues(forKeys:[.isDirectoryKey]), isBundle = url.hasDirectoryPath || flags.isDirectory == true
            let value = try await Task.detached { () throws -> ExplorerDocument in
                func inspection(_ file: URL) throws -> ExplorerDocument {
                    let readout = try JSpaceReadout.load(from:file), lensURL = file.deletingLastPathComponent().appendingPathComponent("lens.json")
                    var lens: JSpaceLens?
                    if FileManager.default.fileExists(atPath:lensURL.path) {
                        let candidate = try JSpaceLens.load(from:lensURL)
                        if try candidate.fingerprint == readout.lensSHA256 && candidate.binding == readout.binding { lens = candidate }
                    }
                    return .jspace(readout,lens)
                }
                if isBundle {
                    let inspectionURL = url.appendingPathComponent("readout-0.json")
                    if FileManager.default.fileExists(atPath:inspectionURL.path) { return try inspection(inspectionURL) }
                    return .features(try FeatureBundle.load(from:url),true)
                }
                let data = try JSONArtifact.readData(from:url,maximumBytes:16*1024*1024)
                let header = try JSONSerialization.jsonObject(with:data) as? [String:Any]
                if header?["kind"] as? String == "koda-jspace-readout" { return try inspection(url) }
                return .features(try FeatureCatalog.load(from:url),false)
            }.value
            guard request == loadID else { return }
            switch value {
            case .features(let value,let replayed): catalog = value; jspace = nil; jspaceLens = nil; query = ""; source = ""; collection = nil; selection = value.features.first?.id; evidence = replayed ? "Source values replayed · model inference not rerun":"Catalog validated · source values not replayed"
            case .jspace(let value,let lens): jspace = value; jspaceLens = lens; catalog = nil; selection = nil
            }
        } catch { if request == loadID { self.error = String(describing:error) } }
    }
    func collect(name: String, notes: String) {
        do { catalog = try catalog?.addingCollection(FeatureCollection(name:name,notes:notes,features:selection.map { [$0] } ?? [])) }
        catch { self.error = String(describing:error) }
    }
    func toggle(_ id: FeatureID, in collection: FeatureCollection) {
        do { catalog = try catalog?.updatingCollection(collection.features.contains(id) ? collection.removing(id):collection.adding(id)) }
        catch { self.error = String(describing:error) }
    }
    func explain(_ id: FeatureID, text: String, author: String, license: String) {
        do { catalog = try catalog?.addingExplanation(FeatureExplanation(text:text,author:author,method:"human",licenseID:license.isEmpty ? nil:license),to:id) }
        catch { self.error = String(describing:error) }
    }
}
private struct CatalogDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.json] }
    var data: Data
    init(data: Data = Data()) { self.data = data }
    init(configuration: ReadConfiguration) throws { data = configuration.file.regularFileContents ?? Data() }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents:data) }
}

@main struct KodaExplorer: App {
    @StateObject private var store = ExplorerStore()
    var body: some Scene {
        WindowGroup("Koda · Feature Explorer") {
            ExplorerView(store:store).frame(minWidth:1100,minHeight:700).task {
                let args = CommandLine.arguments
                if let index = args.firstIndex(of:"--catalog"), index+1 < args.count { await store.load(URL(fileURLWithPath:(args[index+1] as NSString).expandingTildeInPath)) }
            }
        }.defaultSize(width:1360,height:840)
    }
}
private struct ExplorerView: View {
    @ObservedObject var store: ExplorerStore
    @State private var importing = false
    @State private var exporting = false
    @State private var newCollection = false
    @State private var collectionName = ""
    @State private var collectionNotes = ""
    @State private var document = CatalogDocument()
    private let accent = Color(red:0.30,green:0.70,blue:0.60)
    var body: some View {
        Group {
        if let readout = store.jspace { JSpaceExplorerView(readout:readout,lens:store.jspaceLens).id(readout.runID+":"+readout.prompt) } else {
        NavigationSplitView {
            VStack(alignment:.leading,spacing:22) {
                HStack(spacing:12) {
                    Image(systemName:"square.stack.3d.up.fill").font(.title).foregroundStyle(accent)
                    VStack(alignment:.leading) { Text("KODA").font(.system(size:21,weight:.bold,design:.rounded)); Text("Feature laboratory").font(.caption).foregroundStyle(.secondary) }
                }.padding(.top,12)
                Text("LOCAL WORKSPACE").font(.caption2.bold()).foregroundStyle(.secondary)
                Button { store.collection = nil; store.source = "" } label: { Label("All features",systemImage:"square.grid.2x2").frame(maxWidth:.infinity,alignment:.leading) }.buttonStyle(.borderless)
                VStack(alignment:.leading,spacing:10) {
                    Text("SOURCES").font(.caption2.bold()).foregroundStyle(.secondary)
                    ForEach(store.catalog?.spaces ?? [],id:\.key) { space in
                        Button { store.source = space.key; store.collection = nil } label: {
                            VStack(alignment:.leading,spacing:3) { Text(space.sourceID).font(.caption).lineLimit(2); Text(space.representation == .saeLatent ? "SAE latents":"Residual channels").font(.caption2).foregroundStyle(.secondary) }.frame(maxWidth:.infinity,alignment:.leading)
                        }.buttonStyle(.borderless)
                    }
                }
                Divider()
                HStack { Text("COLLECTIONS").font(.caption2.bold()).foregroundStyle(.secondary); Spacer(); Button { newCollection = true } label: { Image(systemName:"plus") }.buttonStyle(.borderless).help("Create a local collection") }
                ForEach(store.catalog?.collections ?? []) { item in
                    Button { store.collection = item.id; store.source = "" } label: { HStack { Image(systemName:"folder"); Text(item.name).lineLimit(1); Spacer(); Text("\(item.features.count)").foregroundStyle(.secondary) }.font(.caption) }.buttonStyle(.borderless)
                }
                Spacer()
                Label("On this Mac",systemImage:"internaldrive").font(.caption).foregroundStyle(.secondary)
                Text("Explore evidence.\nKeep hypotheses separate.").font(.caption).foregroundStyle(.secondary)
            }.padding(20).navigationSplitViewColumnWidth(min:210,ideal:235,max:290)
        } content: {
            VStack(spacing:0) {
                VStack(alignment:.leading,spacing:8) {
                    Text(store.collection.flatMap { id in store.catalog?.collections.first { $0.id == id }?.name } ?? (store.source.isEmpty ? "All features":"Source features")).font(.title2.bold())
                    Text("\(store.matches.count) features · local text filter").font(.caption).foregroundStyle(.secondary)
                    TextField("Filter keys, explanations, tags",text:$store.query).textFieldStyle(.roundedBorder).accessibilityLabel("Local feature filter")
                }.padding(18)
                Divider()
                if store.matches.isEmpty { ContentUnavailableView("No matching features",systemImage:"magnifyingglass",description:Text("Try another literal phrase or select All features.")) }
                List(selection:$store.selection) {
                    ForEach(store.matches) { feature in
                        VStack(alignment:.leading,spacing:7) {
                            HStack { Text("Feature \(feature.id.index)").font(.headline); Spacer(); Text(feature.peakMagnitude,format:.number.precision(.fractionLength(2))).monospacedDigit().foregroundStyle(accent) }
                            Text(feature.explanations.first?.text ?? "No explanation supplied").font(.caption).lineLimit(2).foregroundStyle(.secondary)
                            Text(feature.id.sourceID).font(.system(size:10,design:.monospaced)).foregroundStyle(.tertiary).lineLimit(1)
                        }.padding(.vertical,8).tag(feature.id)
                    }
                }.listStyle(.inset)
            }.navigationSplitViewColumnWidth(min:260,ideal:310,max:420)
        } detail: {
            if let feature = store.selected, let space = store.catalog?.spaces.first(where: { $0.key == feature.id.spaceKey }) {
                FeatureDetail(feature:feature,space:space,store:store)
            } else { ContentUnavailableView("Select a feature",systemImage:"waveform.path",description:Text("Inspect token values and the evidence behind a label.")) }
        }
        }
        }
        .tint(accent)
        .onChange(of:store.query) { store.reconcileSelection() }
        .onChange(of:store.source) { store.reconcileSelection() }
        .onChange(of:store.collection) { store.reconcileSelection() }
        .toolbar {
            ToolbarItemGroup {
                Button { importing = true } label: { Label("Open",systemImage:"folder") }.help("Open a feature catalog, source bundle or J-space readout")
                Button {
                    do {
                        if let catalog = store.catalog { document = CatalogDocument(data:try catalog.encodedData()); exporting = true }
                        else if let readout = store.jspace { try readout.validate(); let data = try JSONArtifact.encode(readout); try require(data.count <= 16*1024*1024,"Readout exceeds export budget"); document = CatalogDocument(data:data); exporting = true }
                    }
                    catch { store.error = String(describing:error) }
                } label: { Label("Save copy",systemImage:"square.and.arrow.up") }
            }
        }
        .fileImporter(isPresented:$importing,allowedContentTypes:[.json,.folder]) { result in
            switch result { case .success(let url): Task { await store.load(url) }; case .failure(let error): store.error = String(describing:error) }
        }
        .fileExporter(isPresented:$exporting,document:document,contentType:.json,defaultFilename:store.jspace == nil ? "koda-feature-catalog":"koda-jspace-readout") { result in if case .failure(let error) = result { store.error = String(describing:error) } }
        .alert("Could not complete the action",isPresented:Binding(get:{ store.error != nil },set:{ if !$0 { store.error = nil } })) { Button("OK") { store.error = nil } } message: { Text(store.error ?? "") }
        .sheet(isPresented:$newCollection) {
            VStack(alignment:.leading,spacing:16) {
                Text("New local collection").font(.title2.bold()); Text("Includes the selected feature. Save a catalog copy to keep your changes.").font(.caption).foregroundStyle(.secondary)
                TextField("Name",text:$collectionName); TextField("Notes",text:$collectionNotes)
                HStack { Button("Cancel") { newCollection = false }; Spacer(); Button("Create") { store.collect(name:collectionName,notes:collectionNotes); collectionName = ""; collectionNotes = ""; newCollection = false }.disabled(collectionName.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty).keyboardShortcut(.defaultAction) }
            }.padding(26).frame(width:420)
        }
    }
}
private struct FeatureDetail: View {
    let feature: FeatureRecord
    let space: FeatureSpace
    @ObservedObject var store: ExplorerStore
    @State private var selectedToken: String?
    @State private var selectedExample: String?
    @State private var addingExplanation = false
    @State private var hypothesis = ""
    @State private var author = "Local user"
    @State private var explanationLicense = ""
    var body: some View {
        ScrollView {
            VStack(alignment:.leading,spacing:24) {
                HStack {
                    Label(space.origin == .synthetic ? "SYNTHETIC FIXTURE":"RECORDED OBSERVATIONS",systemImage:space.origin == .synthetic ? "testtube.2":"waveform.path").font(.caption.bold()).foregroundStyle(space.origin == .synthetic ? .orange:.secondary)
                    Spacer(); Text("Layer \(space.layer)").font(.caption).foregroundStyle(.secondary)
                }
                VStack(alignment:.leading,spacing:9) {
                    Text("Feature \(feature.id.index)").font(.system(size:34,weight:.semibold,design:.rounded))
                    Text(feature.id.modelID).font(.headline).foregroundStyle(.secondary)
                    Text(feature.id.sourceID).font(.system(.caption,design:.monospaced)).textSelection(.enabled)
                    Text(space.quantity.rawValue+" · "+space.representation.rawValue).font(.caption).foregroundStyle(.secondary)
                }
                VStack(alignment:.leading,spacing:12) {
                    HStack { Label("Explanation hypotheses",systemImage:"text.bubble").font(.headline); Spacer(); Button("Add hypothesis") { addingExplanation = true }.font(.caption) }
                    if feature.explanations.isEmpty { Text("No explanation supplied.").foregroundStyle(.secondary) }
                    ForEach(feature.explanations) { explanation in
                        VStack(alignment:.leading,spacing:8) { Text(explanation.text).textSelection(.enabled); Text(explanation.author+" · "+explanation.method).font(.caption).foregroundStyle(.secondary); Text("License: "+(explanation.licenseID ?? "unspecified")).font(.caption2).foregroundStyle(.secondary); if let reference = explanation.reference { Text(reference).font(.caption).textSelection(.enabled) } }.padding(16).frame(maxWidth:.infinity,alignment:.leading).background(.quaternary.opacity(0.5),in:RoundedRectangle(cornerRadius:12))
                    }
                }
                VStack(alignment:.leading,spacing:12) {
                    HStack { Label("Token activations",systemImage:"waveform").font(.headline); Spacer(); Text("\(feature.examples.count) examples").font(.caption).foregroundStyle(.secondary) }
                    Text("Scale ±\(feature.peakMagnitude.formatted(.number.precision(.fractionLength(4)))) across this feature. + teal · − orange · unmeasured gray.").font(.caption).foregroundStyle(.secondary)
                    if feature.examples.isEmpty { Text("No activation evidence supplied.").foregroundStyle(.secondary) }
                    ForEach(feature.examples.sorted { $0.peakMagnitude > $1.peakMagnitude }) { example in
                        VStack(alignment:.leading,spacing:12) {
                            Text(example.prompt).font(.callout).textSelection(.enabled)
                            LazyVGrid(columns:[GridItem(.adaptive(minimum:80),spacing:6)],alignment:.leading,spacing:6) {
                                ForEach(example.tokens.indices,id:\.self) { position in
                                    let token = example.tokens[position], value = example.value(at:position)
                                    Button { selectedExample = example.id; selectedToken = "Token \(position) · ID \(token.tokenID) · \(String(reflecting:token.display)) · value \(value.map(String.init(describing:)) ?? "unmeasured")" } label: {
                                        VStack(spacing:4) { Text(String(reflecting:token.display)).lineLimit(1); Text(value.map { $0.formatted(.number.precision(.fractionLength(3))) } ?? "—").monospacedDigit().foregroundStyle(.secondary) }.font(.caption).frame(maxWidth:.infinity).padding(.vertical,9).background(color(value),in:RoundedRectangle(cornerRadius:7))
                                    }.buttonStyle(.plain).help("Position \(position), token ID \(token.tokenID), \(value.map(String.init(describing:)) ?? "unmeasured")").accessibilityLabel("Token \(position), \(String(reflecting:token.display)), activation \(value.map(String.init(describing:)) ?? "unmeasured")")
                                }
                            }
                            if selectedExample == example.id, let selectedToken { Text(selectedToken).font(.system(.caption,design:.monospaced)).textSelection(.enabled) }
                            Text("Snapshot "+String(example.snapshotSHA256.prefix(16))+"… · "+example.tokenDisplay).font(.caption2).foregroundStyle(.secondary).textSelection(.enabled)
                        }.padding(16).background(.quaternary.opacity(0.3),in:RoundedRectangle(cornerRadius:12))
                    }
                }
                VStack(alignment:.leading,spacing:10) {
                    Label("Collections",systemImage:"folder").font(.headline)
                    ForEach(store.catalog?.collections ?? []) { collection in
                        HStack { Text(collection.name); Spacer(); Button(collection.features.contains(feature.id) ? "Remove":"Add") { store.toggle(feature.id,in:collection) } }.font(.caption)
                    }
                    Text("Changes stay in this window until you save a copy.").font(.caption2).foregroundStyle(.secondary)
                }
                Divider()
                Text(store.evidence).font(.caption).foregroundStyle(.secondary)
                Text(space.attribution).font(.caption2).foregroundStyle(.secondary).textSelection(.enabled)
                Text("Observation does not establish causation. This browser does not execute steering or generate explanations.").font(.caption2).foregroundStyle(.secondary)
            }.padding(30).frame(maxWidth:900,alignment:.leading)
        }.onChange(of:feature.id) { selectedToken = nil }
        .sheet(isPresented:$addingExplanation) {
            VStack(alignment:.leading,spacing:14) {
                Text("Add a hypothesis").font(.title2.bold())
                Text("Describe a pattern to investigate. Labels are observations and hypotheses, not proof of a concept.").font(.caption).foregroundStyle(.secondary)
                TextEditor(text:$hypothesis).frame(height:120).border(.quaternary).accessibilityLabel("Hypothesis text")
                TextField("Author",text:$author); TextField("License (optional)",text:$explanationLicense)
                HStack { Button("Cancel") { addingExplanation = false }; Spacer(); Button("Add") { store.explain(feature.id,text:hypothesis,author:author,license:explanationLicense); hypothesis = ""; addingExplanation = false }.disabled(hypothesis.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty || author.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty).keyboardShortcut(.defaultAction) }
            }.padding(24).frame(width:460)
        }
    }
    private func color(_ value: Double?) -> Color {
        guard let value, value != 0, feature.peakMagnitude > 0 else { return .gray.opacity(0.08) }
        return (value > 0 ? Color.teal:Color.orange).opacity(0.10+0.45*abs(value)/feature.peakMagnitude)
    }
}
