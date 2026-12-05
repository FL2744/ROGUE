import SwiftUI
import AppKit
struct InferenceView:View {
 @EnvironmentObject var s:Workspace
 var chat:Bool
 var body:some View{VStack(alignment:.leading,spacing:18){
  Text("Generation runs as a queued ARC GPU job. Chat uses plain-text role labels; pretrained weights are not automatically instruction-following. Results appear after you fetch the completed job.").foregroundStyle(.secondary)
  Panel(title:"Generation settings"){
   Field(name:"Model export",value:$s.p.model);Field(name:"Maximum new tokens",value:$s.p.tokens)
   HStack{Field(name:"Temperature (0 = greedy)",value:$s.inferenceSession.temperature);Field(name:"Top-p",value:$s.inferenceSession.topP)}
   Field(name:"Random seed",value:$s.inferenceSession.seed)
   DisclosureGroup("CAA steering"){Field(name:"Calibrated basis",value:$s.p.basis);Field(name:"Signed strength",value:$s.p.strength);Field(name:"Relative RMS cap",value:$s.p.budget)}
  }
  if chat {
   Panel(title:"Conversation"){
    Field(name:"System text (optional)",value:$s.inferenceSession.system)
    if s.inferenceSession.messages.isEmpty{Text("Start a conversation with your exported ROGUE model.").foregroundStyle(.secondary)}
    ForEach(s.inferenceSession.messages){m in VStack(alignment:.leading,spacing:5){Text(m.role.uppercased()).font(.caption.bold());Text(m.content).textSelection(.enabled)}.padding(12).frame(maxWidth:.infinity,alignment:.leading).background(.primary.opacity(m.role=="user" ? 0.07:0.03),in:RoundedRectangle(cornerRadius:8))}
    TextEditor(text:$s.inferenceSession.draft).frame(height:90).border(.secondary.opacity(0.25))
    HStack{Button("Review chat job…"){s.prepareInference("chat")}.buttonStyle(MonochromeActionStyle());Button("New chat"){s.newChat()};Button("Export history…"){s.exportInference()}}.disabled(s.busy)
    Text("Full history plus the reply must fit 1,024 tokens. Oversized requests fail with a token-count explanation; history is never silently truncated.").font(.caption).foregroundStyle(.secondary)
   }
  } else {
   Panel(title:"Text completion"){
    Text("Prompt").font(.headline);TextEditor(text:$s.inferenceSession.completionPrompt).frame(height:150).border(.secondary.opacity(0.25))
    HStack{Button("Review completion job…"){s.prepareInference("completion")}.buttonStyle(MonochromeActionStyle());Button("Export results…"){s.exportInference()}}.disabled(s.busy)
   }
  }
  Panel(title:"Requests and results"){
   ForEach(s.inferenceSession.jobs.filter{$0.mode==(chat ? "chat":"completion")}.reversed()){job in
    VStack(alignment:.leading,spacing:8){HStack{Text(job.state+" · "+(job.jobID.isEmpty ? "Not submitted":"Job "+job.jobID)).font(.headline);Spacer();if job.state != "Discarded"{Button("Fetch result"){s.fetchInference(job.id)}.disabled(s.busy)};if ["Prepared","Submitted"].contains(job.state){Button("Discard request"){s.discardInference(job.id)}}}
     if !job.text.isEmpty{Text(job.text).textSelection(.enabled);Button("Copy output"){NSPasteboard.general.clearContents();NSPasteboard.general.setString(job.text,forType:.string)}}
     DisclosureGroup("Request and metadata"){Text(job.requestJSON+"\n"+job.details).font(.system(size:11,design:.monospaced)).textSelection(.enabled)}
    }.padding(.vertical,8);Divider()
   }
   Text("Discard only removes a request from the conversation workflow; cancel its job in Jobs + logs if needed. History is stored on this Mac and exported only when you choose.").font(.caption).foregroundStyle(.secondary)
  }
 }.onDisappear{s.saveInference()}}
}
