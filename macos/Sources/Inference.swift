import Foundation
import SwiftUI
import AppKit

struct ChatMessage: Codable, Identifiable { var id=UUID(); var role:String; var content:String }
struct InferenceJob: Codable, Identifiable {
 var id:String; var mode:String; var output:String; var host:String; var user:String
 var jobID=""; var state="Prepared"; var text=""; var details=""; var prompt:String
 var requestJSON:String
 var backend:String?=nil
}
struct InferenceSession: Codable {
 var messages:[ChatMessage]=[];var jobs:[InferenceJob]=[]
 var draft="";var completionPrompt="The purpose of scientific research is";var system=""
 var temperature="0";var topP="0.95";var seed="42"
}
extension Workspace {
 func saveInference(){do{try JSONEncoder().encode(inferenceSession).write(to:support.appendingPathComponent("inference.json"),options:.atomic)}catch{self.error=error.localizedDescription}}
 func prepareInference(_ mode:String){
  do{
   try resources()
   guard !inferenceSession.jobs.contains(where:{$0.mode=="chat" && ["Prepared","Submitted","Running","Interrupted"].contains($0.state)}) || mode != "chat" else{throw Failure.message("Fetch or discard the pending chat request before sending another turn.")}
   guard let n=Int(p.tokens),(1...512).contains(n),let temperature=Double(inferenceSession.temperature),temperature.isFinite,(0...2).contains(temperature),let top=Double(inferenceSession.topP),top>0,top<=1,let seed=UInt32(inferenceSession.seed),let strength=Double(p.strength),strength.isFinite,abs(strength)<=10,let budget=Double(p.budget),budget.isFinite,(0...2).contains(budget) else{throw Failure.message("Check output tokens, temperature, top-p, seed, and CAA controls.")}
   let id=UUID().uuidString;let folder=p.root+"/runs/inference/"+id
   var request:[String:Any] = ["id":id,"mode":mode,"max_tokens":n,"temperature":temperature,"top_p":top,"seed":seed,"strength":strength,"budget":budget,"basis":path(p.basis)]
   let prompt=mode=="chat" ? inferenceSession.draft:inferenceSession.completionPrompt
   guard !prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else{throw Failure.message("Enter a message or completion prompt.")}
   if mode=="chat"{request["system"]=inferenceSession.system;request["messages"]=(inferenceSession.messages+[ChatMessage(role:"user",content:prompt)]).map{["role":$0.role,"content":$0.content]}}
   else{request["prompt"]=prompt}
   let data=try JSONSerialization.data(withJSONObject:request,options:[.prettyPrinted,.sortedKeys]);let encoded=data.base64EncodedString()
   let body="mkdir -p "+quote(folder)+"\nprintf %s "+quote(encoded)+" | base64 --decode > "+quote(folder+"/request.json")+"\ncd "+quote(p.root+"/source")+"\n"+cli(["infer-file","--model",path(p.model),"--request",folder+"/request.json","--output",folder+"/result.json","--device","cuda","--threads",p.cpus])
   inferenceSession.jobs.append(InferenceJob(id:id,mode:mode,output:folder+"/result.json",host:p.host,user:p.user,prompt:prompt,requestJSON:String(decoding:data,as:UTF8.self)))
   pendingInferenceID=id;script=header(mode)+body;prepared=mode=="chat" ? "Chat":"Completion";preview=true;saveInference();save()
  }catch{self.error=error.localizedDescription}
 }
 func fetchInference(_ id:String){
  if inferenceSession.jobs.first(where:{$0.id==id})?.backend=="saved_peers"{fetchLocalResult(id);return}
  guard let job=inferenceSession.jobs.first(where:{$0.id==id}),job.state != "Discarded" else{return}
  guard p.host==job.host,p.user==job.user else{error="Reconnect to the host and user that submitted this request.";return}
  let code="if [ -f "+quote(job.output)+" ]; then cat -- "+quote(job.output)+"; else printf '%s\\n' 'ROGUE_RESULT_PENDING'; "+(job.jobID.isEmpty ? "" : "sacct -j "+quote(job.jobID)+" -X --format=JobID,State,ExitCode -n")+"; fi\n"
  remote(code){output in
   guard let index=self.inferenceSession.jobs.firstIndex(where:{$0.id==id}) else{return}
   guard let start=output.range(of:"{\n"),let end=output.range(of:"}",options:.backwards),let data=String(output[start.lowerBound...end.lowerBound]).data(using:.utf8),let result=try? JSONSerialization.jsonObject(with:data) as? [String:Any],result["request_id"] as? String==id else{self.status="Result not ready; see Jobs + logs for Slurm status.";return}
   if result["status"] as? String=="complete" {
    let text=result["text"] as? String ?? ""
    if job.mode=="chat",self.inferenceSession.jobs[index].state != "Complete" {
     self.inferenceSession.messages.append(ChatMessage(role:"user",content:job.prompt));self.inferenceSession.messages.append(ChatMessage(role:"assistant",content:text.isEmpty ? "[No text generated]":text));self.inferenceSession.draft=""
    }
    self.inferenceSession.jobs[index].state="Complete";self.inferenceSession.jobs[index].text=text
   }else{self.inferenceSession.jobs[index].state="Failed";self.inferenceSession.jobs[index].text=result["error"] as? String ?? "Generation failed"}
   self.inferenceSession.jobs[index].details=String(decoding:data,as:UTF8.self);self.saveInference();self.status="Inference result retrieved"
  }
 }
 func discardInference(_ id:String){if let i=inferenceSession.jobs.firstIndex(where:{$0.id==id}){inferenceSession.jobs[i].state="Discarded";saveInference()}}
 func newChat(){guard !inferenceSession.jobs.contains(where:{$0.mode=="chat" && ["Prepared","Submitted","Running","Interrupted"].contains($0.state)}) else{error="Fetch or discard the pending request first. Discarding does not cancel its Slurm job.";return};inferenceSession.messages=[];inferenceSession.draft="";saveInference()}
 func exportInference(){let panel=NSSavePanel();panel.nameFieldStringValue="ROGUE-inference.json";if panel.runModal() == .OK,let url=panel.url{do{try JSONEncoder().encode(inferenceSession).write(to:url,options:.atomic)}catch{self.error=error.localizedDescription}}}
}
