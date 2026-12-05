import SwiftUI
import AppKit
struct InferenceView:View {
 @EnvironmentObject var s:Workspace
 var chat:Bool
 @State private var showLocalSettings=true
 var body:some View{VStack(alignment:.leading,spacing:18){
  BlueTabs(title:"Run with",selection:$s.localGeneration.backend,options:[("ARC GPU job","ARC"),("Local + saved peers","Saved peers")]).disabled(s.busy)
  Text(s.localGeneration.backend=="ARC" ? "Generation runs as a queued ARC GPU job. Fetch its result after completion.":"Shared context and decoding run locally; selected saved peers supply FFN outputs. Results appear automatically when generation finishes.").foregroundStyle(.secondary)
  Text("Chat uses plain-text role labels; pretrained weights are not automatically instruction-following.").font(.caption).foregroundStyle(.secondary)
  if s.localGeneration.backend=="Saved peers"{Panel(title:"Local runtime and workers"){DisclosureGroup("Configuration · \(s.localGeneration.selected.count) selected workers",isExpanded:$showLocalSettings){LocalPeerSettingsView(peers:s.peerStore)}}}
  Panel(title:"Generation settings"){
   if s.localGeneration.backend=="ARC"{Field(name:"ARC model export",value:$s.p.model)};Field(name:"Maximum new tokens",value:$s.p.tokens)
   HStack{Field(name:"Temperature (0 = greedy)",value:$s.inferenceSession.temperature);Field(name:"Top-p",value:$s.inferenceSession.topP)}
   Field(name:"Random seed",value:$s.inferenceSession.seed)
   DisclosureGroup("CAA steering"){if s.localGeneration.backend=="ARC"{Field(name:"Calibrated basis",value:$s.p.basis)}else{Field(name:"Local calibrated basis",value:$s.localGeneration.basis)};Field(name:"Signed strength",value:$s.p.strength);Field(name:"Relative RMS cap",value:$s.p.budget)}
  }
  if chat {
   Panel(title:"Conversation"){
    Field(name:"System text (optional)",value:$s.inferenceSession.system)
    if s.inferenceSession.messages.isEmpty{Text("Start a conversation with your exported ROGUE model.").foregroundStyle(.secondary)}
    ForEach(s.inferenceSession.messages){m in VStack(alignment:.leading,spacing:5){Text(m.role.uppercased()).font(.caption.bold());Text(m.content).textSelection(.enabled)}.padding(12).frame(maxWidth:.infinity,alignment:.leading).background(.primary.opacity(m.role=="user" ? 0.07:0.03),in:RoundedRectangle(cornerRadius:8))}
    TextEditor(text:$s.inferenceSession.draft).frame(height:90).border(.secondary.opacity(0.25))
    HStack{Button(s.localGeneration.backend=="ARC" ? "Review chat job…":"Generate with peers"){if s.localGeneration.backend=="ARC"{s.prepareInference("chat")}else{s.generateWithPeers("chat")}}.buttonStyle(MonochromeActionStyle());Button("New chat"){s.newChat()};Button("Export history…"){s.exportInference()}}.disabled(s.busy)
    Text("Full history plus the reply must fit 1,024 tokens. Oversized requests fail with a token-count explanation; history is never silently truncated.").font(.caption).foregroundStyle(.secondary)
   }
  } else {
   Panel(title:"Text completion"){
    Text("Prompt").font(.headline);TextEditor(text:$s.inferenceSession.completionPrompt).frame(height:150).border(.secondary.opacity(0.25))
    HStack{Button(s.localGeneration.backend=="ARC" ? "Review completion job…":"Generate with peers"){if s.localGeneration.backend=="ARC"{s.prepareInference("completion")}else{s.generateWithPeers("completion")}}.buttonStyle(MonochromeActionStyle());Button("Export results…"){s.exportInference()}}.disabled(s.busy)
   }
  }
  if s.localProcess != nil{Button("Cancel local generation"){s.cancelLocalGeneration()}}
  Panel(title:"Requests and results"){
   ForEach(s.inferenceSession.jobs.filter{$0.mode==(chat ? "chat":"completion")}.reversed()){job in
    VStack(alignment:.leading,spacing:8){HStack{Text(job.state+" · "+(job.backend=="saved_peers" ? "Local + saved peers":job.jobID.isEmpty ? "Not submitted":"Job "+job.jobID)).font(.headline);Spacer();if !["Discarded","Cancelled","Running"].contains(job.state){Button(job.backend=="saved_peers" ? "Read local result":"Fetch result"){s.fetchInference(job.id)}.disabled(s.busy)};if ["Prepared","Submitted","Interrupted"].contains(job.state){Button("Discard request"){s.discardInference(job.id)}}}
     if !job.text.isEmpty{Text(job.text).textSelection(.enabled);Button("Copy output"){NSPasteboard.general.clearContents();NSPasteboard.general.setString(job.text,forType:.string)}}
     DisclosureGroup("Request and metadata"){Text(job.requestJSON+"\n"+job.details).font(.system(size:11,design:.monospaced)).textSelection(.enabled)}
    }.padding(.vertical,8);Divider()
   }
   Text("Discard only removes a request from the conversation workflow; cancel its job in Jobs + logs if needed. History is stored on this Mac and exported only when you choose.").font(.caption).foregroundStyle(.secondary)
  }
 }.onDisappear{s.saveInference();s.saveLocalGeneration()}}
}
