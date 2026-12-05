import SwiftUI
import AppKit
@main struct RogueApp:App {
 @StateObject var s=Workspace()
 var body:some Scene {WindowGroup {MainView().environmentObject(s).frame(minWidth:1080,minHeight:760).preferredColorScheme(s.p.appearance=="Dark" ? .dark:s.p.appearance=="Light" ? .light:nil)}.defaultSize(width:1280,height:880).commands{CommandGroup(replacing:.newItem){};CommandGroup(after:.saveItem){Button("Save profile"){s.save()}.keyboardShortcut("s");Button("Export session log…"){s.exportLog()}}}}
}
struct MonochromeActionStyle:ButtonStyle {
 @Environment(\.colorScheme) var scheme
 @Environment(\.isEnabled) var enabled
 func makeBody(configuration:Configuration)->some View {
  configuration.label.foregroundStyle(scheme == .dark ? Color.black:Color.white)
   .padding(.horizontal,12).padding(.vertical,6)
   .background(scheme == .dark ? Color.white:Color.black,in:RoundedRectangle(cornerRadius:6))
   .opacity(enabled ? (configuration.isPressed ? 0.75:1):0.4)
 }
}
struct Panel<Content:View>:View {
 var title:String;@ViewBuilder var content:Content
 var body:some View {GroupBox{VStack(alignment:.leading,spacing:12){Text(title.uppercased()).font(.system(size:10,weight:.semibold,design:.monospaced)).tracking(1.4);content}.padding(8).frame(maxWidth:.infinity,alignment:.leading)}}
}
// Explicit selection color keeps navigation blue regardless of the system accent.
struct BlueTabs<Selection:Hashable>:View {
 var title:String
 @Binding var selection:Selection
 var options:[(String,Selection)]
 var body:some View {
  HStack(spacing:8){
   Text(title)
   HStack(spacing:2){ForEach(options.indices,id: \.self){index in
    let option=options[index]
    Button{selection=option.1}label:{
     Text(option.0).frame(maxWidth:.infinity).padding(.vertical,5).padding(.horizontal,8)
      .foregroundStyle(selection==option.1 ? Color.white:Color.primary)
      .background(selection==option.1 ? Color(nsColor:.systemBlue):Color.clear,in:RoundedRectangle(cornerRadius:5))
    }.buttonStyle(.plain).accessibilityAddTraits(selection==option.1 ? .isSelected:[])
   }}.padding(2).background(.primary.opacity(0.055),in:RoundedRectangle(cornerRadius:7))
  }.accessibilityElement(children:.contain).accessibilityLabel(title)
 }
}
struct Field:View {var name:String;@Binding var value:String;var body:some View{HStack{Text(name).foregroundStyle(.secondary).frame(width:170,alignment:.leading);TextField(name,text:$value).textFieldStyle(.roundedBorder)}}}
struct MainView:View {
 @EnvironmentObject var s:Workspace
 @Environment(\.colorScheme) var scheme

 var body:some View{VStack(spacing:0){header;Divider();HStack(spacing:0){sidebar;Divider();VStack(alignment:.leading,spacing:18){workspaceNavigation;ScrollView{VStack(alignment:.leading,spacing:18){Text(s.tab).font(.system(size:24,weight:.semibold));content}.padding(.bottom,4)}}.padding(22)};Divider();HStack{Circle().fill(s.busy ? .orange:.secondary).frame(width:7,height:7);Text(s.status).font(.system(size:11,design:.monospaced));Spacer();Text("RESEARCH PROTOTYPE · GPU COMPUTE ON ARC").font(.system(size:9,design:.monospaced))}.padding(12)}.background(scheme == .dark ? Color.black:Color.white).foregroundStyle(.primary).alert("ROGUE",isPresented:Binding(get:{!s.error.isEmpty},set:{if !$0{s.error=""}})){Button("OK"){s.error=""}}message:{Text(s.error)}.sheet(isPresented:$s.preview){scriptSheet}}
 var header:some View{HStack(spacing:18){VStack(alignment:.leading,spacing:4){Text("ROGUE").font(.system(size:48,weight:.black)).tracking(-2.5);Text("RESILIENT OUTPUT GENERATION USING ENSEMBLES").font(.system(size:9,design:.monospaced)).tracking(1.2);Text("Shared context → Independent workers → CAA → Decoder").font(.system(size:11)).foregroundStyle(.secondary)};Spacer();VStack(alignment:.trailing){Text("ARC RESEARCH WORKSPACE").font(.system(size:10,design:.monospaced));Picker("Appearance",selection:$s.p.appearance){Text("System").tag("System");Text("Light").tag("Light");Text("Dark").tag("Dark")}.pickerStyle(.segmented).labelsHidden().frame(width:210);if s.busy{ProgressView().controlSize(.small)}}}.padding(24)}
 var sidebar:some View{VStack(alignment:.leading,spacing:8){Text("ONE A100 · FOUR WORKERS").font(.system(size:10,design:.monospaced));Text("Start with a short benchmark. ARC throughput is benchmarked. Language quality remains unvalidated.").font(.caption).foregroundStyle(.secondary);Text("EXPERIMENTAL SOFTWARE").font(.system(size:10,weight:.semibold,design:.monospaced)).tracking(1.2).foregroundStyle(Color.red);Spacer();Button("Project + proposal"){NSWorkspace.shared.open(URL(string:"https://huggingface.co/will-taggart/ROGUE")!)};Button("Training instructions"){NSWorkspace.shared.open(URL(string:"https://huggingface.co/will-taggart/ROGUE/tree/main/training")!)};Button("Export logs…"){s.exportLog()};Text("v0.2.0 · macOS 15+").font(.caption2).foregroundStyle(.secondary)}.padding(18).frame(width:240)}
 var workspaceGroup:Int {switch s.tab {case "Connection","Peers":return 0;case "Setup + corpus","Training":return 1;case "Chat","Completions","Inference + CAA":return 2;default:return 3}}
 var workspaceSelection:Binding<Int>{Binding(get:{workspaceGroup},set:{s.tab=["Connection","Setup + corpus","Chat","Experiments"][$0]})}
 var workspaceNavigation:some View {VStack(spacing:12){
  BlueTabs(title:"Workspace",selection:workspaceSelection,options:[("01  Connection",0),("02  Training",1),("03  Generation",2),("04  Research",3)])
  if workspaceGroup==0 {BlueTabs(title:"Connection workspace",selection:$s.tab,options:[("ARC connection","Connection"),("Peers","Peers")])}
  if workspaceGroup==1 {BlueTabs(title:"Training workspace",selection:$s.tab,options:[("Setup + corpus","Setup + corpus"),("Pretraining","Training")])}
  if workspaceGroup==2 {BlueTabs(title:"Generation workspace",selection:$s.tab,options:[("Chat","Chat"),("Completions","Completions"),("Inference + CAA","Inference + CAA")])}
  if workspaceGroup==3 {BlueTabs(title:"Research workspace",selection:$s.tab,options:[("Experiments","Experiments"),("Jobs + logs","Jobs + logs")])}
 }}
 @ViewBuilder var content:some View {switch s.tab {
 case "Connection":connection
 case "Peers":PeersView(store:s.peerStore)
 case "Setup + corpus":setup
 case "Training":training
 case "Chat":InferenceView(chat:true)
 case "Completions":InferenceView(chat:false)
 case "Inference + CAA":inference
 case "Experiments":experiments
 default:logs
 }}
 var connection:some View{VStack(alignment:.leading,spacing:18){Text("Use your ARC account. SSH authentication and Duo prompts use native dialogs; credentials are not saved by ROGUE.").foregroundStyle(.secondary);Panel(title:"SSH profile"){Field(name:"Host",value:$s.p.host);Field(name:"VT username",value:$s.p.user);HStack{Button("Check connection + quota"){s.connect()};Button("Discover ARC resources"){s.inspect()};Button("Save profile"){s.save()}}.disabled(s.busy)};Panel(title:"Allocation and workspace"){Field(name:"Slurm account",value:$s.p.account);Field(name:"Partition",value:$s.p.partition);Field(name:"Workspace (absolute)",value:$s.p.root);Field(name:"Python module (optional)",value:$s.p.module);Text("Choose an existing writable project directory, for example /projects/your_group/rogue. Use an ARC Python 3.11/3.12 module discovered above. No module name is assumed.").font(.caption).foregroundStyle(.secondary);HStack{Field(name:"CPUs",value:$s.p.cpus);Field(name:"Memory (GB)",value:$s.p.memory)};Field(name:"Wall time HH:MM:SS",value:$s.p.walltime)}}}
 var setup:some View{VStack(alignment:.leading,spacing:18){Panel(title:"Install on an allocated GPU node"){Text("The setup job downloads the public source and installs PyTorch and dependencies on ARC. It reuses an existing source checkout without overwriting it. The Mac app contains no Python environment or corpus.");Button("Prepare installation job…"){s.prepare("Install")}.disabled(s.busy)};Panel(title:"Prepare FineWeb training streams"){Field(name:"Output corpus directory",value:$s.p.data);Field(name:"FineWeb commit",value:$s.p.datasetRevision);Field(name:"Maximum source tokens",value:$s.p.maxDataTokens);Field(name:"Extra branch overlap",value:$s.p.overlap);Text("Start with 10,000,000 tokens; set 0 for the full 10BT sample. Output directory must not already exist. About 1% of documents go to validation; the remaining documents split into 10% warm-up and four branch streams. Hash routing keeps identical text in the same split. Fractions are approximate token counts.").font(.caption).foregroundStyle(.secondary);Button("Prepare corpus job…"){s.prepare("Prepare corpus")}.disabled(s.busy)}}}
 var training:some View{VStack(alignment:.leading,spacing:18){Panel(title:"Two-phase pretraining"){Picker("Phase",selection:$s.p.phase){Text("Shared warm-up").tag("Warm-up");Text("Independent worker").tag("Independent worker")}.pickerStyle(.segmented);Field(name:"Run name",value:$s.p.runName);Field(name:"Optimizer steps",value:$s.p.steps);HStack{Field(name:"Sequence length",value:$s.p.seq);Field(name:"Microbatch",value:$s.p.batch)};Field(name:"Accumulation steps",value:$s.p.accum);if s.p.phase=="Independent worker"{Picker("Worker",selection:$s.p.branch){ForEach(0..<4){Text("Worker \($0)").tag(String($0))}};Field(name:"Warm-up export",value:$s.p.initModel)};Field(name:"Resume checkpoint",value:$s.p.resume);Text("Leave resume empty for a new run. To continue, use runs/RUN/latest.pt with the same data, phase and total step budget. Name independent runs branch-0 through branch-3 for the default merge workflow.").font(.caption).foregroundStyle(.secondary);Button("Review training job…"){s.prepare("Train")}.disabled(s.busy)};Panel(title:"Assemble independently trained workers"){Field(name:"Original warm-up export",value:$s.p.initModel);Field(name:"Merged model output",value:$s.p.model);Text("Checks that context and decoder weights match exactly before combining worker exports. Output must be a new directory.").font(.caption).foregroundStyle(.secondary);Button("Prepare merge job…"){s.prepare("Merge workers")}.disabled(s.busy)}}}
 var inference:some View{VStack(alignment:.leading,spacing:18){Panel(title:"Model and generation"){Field(name:"Model export",value:$s.p.model);TextEditor(text:$s.p.prompt).font(.body).frame(height:110).overlay(RoundedRectangle(cornerRadius:5).stroke(.secondary.opacity(0.3)));Field(name:"Maximum new tokens",value:$s.p.tokens);Button("Prepare generation job…"){s.prepare("Generate")}.disabled(s.busy)};Panel(title:"Contrastive activation addition"){Field(name:"Matched pairs JSON",value:$s.p.pairFile);Field(name:"Calibrated basis",value:$s.p.basis);HStack{Button("Upload pairs JSON…"){uploadPairs()};Button("Prepare calibration job…"){s.prepare("Calibrate CAA")}}.disabled(s.busy);Field(name:"Signed strength",value:$s.p.strength);Field(name:"Relative RMS cap",value:$s.p.budget);Text("Strength 0 bypasses steering exactly. Positive and negative strengths apply opposite directions. Each worker has its own calibrated vector, injected before decoder normalization. Recalibrate after changing model weights. This does not establish behavioral efficacy.").font(.caption).foregroundStyle(.secondary)}}}
 var experiments:some View{VStack(alignment:.leading,spacing:18){Panel(title:"Worker-subset quality"){Field(name:"Validation batches",value:$s.p.evalBatches);Text("Evaluate all 15 nonempty worker subsets on validation tokens. Logs include NLL, timing, aggregation and CAA settings. Current strength and budget apply; compare 0, positive and negative strengths using separate reports.");Button("Prepare evaluation job…"){s.prepare("Evaluate")}.disabled(s.busy)};Panel(title:"Distributed TLS smoke experiment"){Text("Launch separate context, four worker and decoder processes on one allocated node, using temporary development certificates. Test full availability, each nonempty subset, and actual process loss. This validates the protocol locally; it does not measure Internet performance or certify production PKI.");Button("Prepare TLS experiment…"){s.prepare("Test TLS")}.disabled(s.busy)};Text("All compute actions open an editable Slurm script. Submitting queues a job; it does not guarantee immediate GPU availability.").font(.caption).foregroundStyle(.secondary)}}
 var logs:some View{VStack(alignment:.leading,spacing:18){HStack{Button("Refresh jobs"){s.jobs()};Field(name:"Job ID",value:$s.p.jobID);Button("Read log"){s.tail()};Button("Cancel job…"){s.cancelJob()}}.disabled(s.busy);HStack{Button("Export session log…"){s.exportLog()};Button("Fetch run metrics…"){fetchMetrics()}};ScrollView([.horizontal,.vertical]){Text(s.log.isEmpty ? "Connection checks, job IDs and output will appear here.":s.log).font(.system(size:11,design:.monospaced)).textSelection(.enabled).frame(maxWidth:.infinity,alignment:.topLeading).padding(14)}.frame(minHeight:430).background(.primary.opacity(0.025),in:RoundedRectangle(cornerRadius:8));Text("Closing ROGUE does not cancel submitted Slurm jobs. Refresh jobs after reconnecting. Logs may contain prompts and generated text; review before sharing.").font(.caption).foregroundStyle(.secondary)}}
 var scriptSheet:some View{VStack(alignment:.leading,spacing:14){Text("Review: "+s.prepared).font(.title2);Text("This is the exact script that will be sent to sbatch. Check the account, paths, time and token budget.").foregroundStyle(.secondary);TextEditor(text:$s.script).font(.system(size:12,design:.monospaced));HStack{Button("Save script…"){s.exportScript()};Spacer();Button("Close"){s.preview=false};Button("Submit to Slurm"){s.submit()}.buttonStyle(MonochromeActionStyle()).disabled(s.busy)}}.padding(24).frame(width:900,height:680)}
 func uploadPairs(){let panel=NSOpenPanel();panel.allowedFileTypes=["json"];if panel.runModal() == .OK,let url=panel.url{do{let data=try Data(contentsOf:url);guard data.count<1024*1024,let pairs=try JSONSerialization.jsonObject(with:data) as? [[String:String]],!pairs.isEmpty,pairs.allSatisfy({$0["positive"] != nil && $0["negative"] != nil}) else{throw Workspace.Failure.message("Provide a JSON array of positive/negative text pairs, under 1 MB.")};let target=s.path(s.p.pairFile);s.remote("set -e\nmkdir -p "+quote((target as NSString).deletingLastPathComponent)+"\nif [ -e "+quote(target)+" ]; then echo 'File exists; choose a new pairs path to avoid overwriting it.' >&2; exit 1; fi\nprintf %s "+quote(data.base64EncodedString())+" | base64 --decode > "+quote(target)+"\n")}catch{s.error=error.localizedDescription}}}
 func fetchMetrics(){guard valid(s.p.runName,"^[A-Za-z0-9_-]+$") else{s.error="Set a run name in Training.";return};s.remote("tail -n 200 -- "+quote(s.p.root+"/runs/"+s.p.runName+"/metrics.jsonl")+"\n")}
}
