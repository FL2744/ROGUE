import Foundation
import SwiftUI
import AppKit

struct LocalGenerationSettings:Codable {
 var backend="ARC"
 var python="",model="",basis=""
 var threads="4",timeout="10",transport="binary"
 var selected:[UUID]=[]
}
extension Workspace {
 func saveLocalGeneration(){do{try JSONEncoder().encode(localGeneration).write(to:support.appendingPathComponent("local-generation.json"),options:.atomic)}catch{self.error=error.localizedDescription}}
 func localRequest(_ mode:String) throws -> (String,String,[String:Any],[SavedPeer]) {
  guard !busy else{throw Failure.message("Wait for the current operation to finish.")}
  guard !inferenceSession.jobs.contains(where:{$0.mode=="chat" && ["Prepared","Submitted","Running","Interrupted"].contains($0.state)}) || mode != "chat" else{throw Failure.message("Finish or discard the pending chat request first.")}
  guard localGeneration.python.hasPrefix("/"),FileManager.default.isExecutableFile(atPath:localGeneration.python),localGeneration.model.hasPrefix("/"),
   let threads=Int(localGeneration.threads),(1...64).contains(threads),let timeout=Double(localGeneration.timeout),timeout.isFinite,(1...60).contains(timeout),["binary","json"].contains(localGeneration.transport) else{throw Failure.message("Choose an executable local Python, absolute model directory, 1–64 threads and a 1–60 second peer timeout.")}
  guard let n=Int(p.tokens),(1...512).contains(n),let temperature=Double(inferenceSession.temperature),temperature.isFinite,(0...2).contains(temperature),let top=Double(inferenceSession.topP),top>0,top<=1,let seed=UInt32(inferenceSession.seed),let strength=Double(p.strength),strength.isFinite,abs(strength)<=10,let budget=Double(p.budget),budget.isFinite,(0...2).contains(budget) else{throw Failure.message("Check output tokens, temperature, top-p, seed and CAA controls.")}
  if strength != 0 && !localGeneration.basis.hasPrefix("/"){throw Failure.message("Choose an absolute local CAA basis path, or set strength to zero.")}
  let peers=peerStore.peers.filter{localGeneration.selected.contains($0.id)}
  guard !peers.isEmpty,Set(peers.map{$0.invitation.worker}).count==peers.count else{throw Failure.message("Select saved peers with distinct worker IDs. Remove missing entries from the selection.")}
  for peer in peers {_ = try peer.invitation.validated();guard !peer.caPath.isEmpty,!peer.identityPath.isEmpty else{throw Failure.message("Save CA and identity paths in Connection → Peers for \(peer.invitation.name).")}}
  let id=UUID().uuidString;let prompt=mode=="chat" ? inferenceSession.draft:inferenceSession.completionPrompt
  guard !prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else{throw Failure.message("Enter a message or completion prompt.")}
  var request:[String:Any]=["id":id,"mode":mode,"max_tokens":n,"temperature":temperature,"top_p":top,"seed":seed,"strength":strength,"budget":budget,"basis":localGeneration.basis]
  if mode=="chat" {request["system"]=inferenceSession.system;request["messages"]=(inferenceSession.messages+[ChatMessage(role:"user",content:prompt)]).map{["role":$0.role,"content":$0.content]}}
  else{request["prompt"]=prompt}
  return (id,prompt,request,peers)
 }
 func generateWithPeers(_ mode:String) {
  do {
   let (id,prompt,request,peers)=try localRequest(mode)
   var wirePeers:[[String:Any]]=[]
   for peer in peers {
    var item=try JSONSerialization.jsonObject(with:JSONEncoder().encode(peer)) as! [String:Any]
    item["password"]=peerPasswords[peer.id] ?? "";wirePeers.append(item)
   }
   let input=try JSONSerialization.data(withJSONObject:["request":request,"peers":wirePeers])
   guard input.count<=1024*1024 else{throw Failure.message("Request exceeds the 1 MiB local limit.")}
   let folder=support.appendingPathComponent("inference").appendingPathComponent(id)
   try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true,attributes:[.posixPermissions:0o700])
   let output=folder.appendingPathComponent("result.json")
   // The persisted request records public provenance only, never client passwords.
   var publicRequest=request
   publicRequest["peers"]=try peers.map{try JSONSerialization.jsonObject(with:$0.invitation.encoded())}
   publicRequest["local_model"]=localGeneration.model;publicRequest["transport"]=localGeneration.transport
   let publicData=try JSONSerialization.data(withJSONObject:publicRequest,options:[.prettyPrinted,.sortedKeys])
   inferenceSession.jobs.append(InferenceJob(id:id,mode:mode,output:output.path,host:"",user:"",state:"Running",prompt:prompt,requestJSON:String(decoding:publicData,as:UTF8.self),backend:"saved_peers"))
   let python=localGeneration.python
   let args=["-m","rogue.cli","infer-peers","--model",localGeneration.model,"--output",output.path,"--device","cpu","--threads",localGeneration.threads,"--timeout",localGeneration.timeout,"--transport",localGeneration.transport,"--parent-pid",String(ProcessInfo.processInfo.processIdentifier)]
   let control=ProcessControl();localProcess=control;peerPasswords.removeAll();busy=true;status="Generating locally with saved peers…";saveInference();saveLocalGeneration()
   Task {
    defer{busy=false;localProcess=nil}
    do {
     let result=try await Subprocess.run(python,args,input:input,timeout:1800,control:control)
     if control.isCancelled {
      if let i=inferenceSession.jobs.firstIndex(where:{$0.id==id}){inferenceSession.jobs[i].state="Cancelled";inferenceSession.jobs[i].text="Local generation cancelled."}
      status="Local generation cancelled";saveInference();return
     }
     if FileManager.default.fileExists(atPath:output.path){try acceptLocalResult(id,data:Data(contentsOf:output))}
     else{throw Failure.message("Local runtime exited \(result.status). \(String(result.error.prefix(2000)))")}
    } catch {
     if control.isCancelled {
      if let i=inferenceSession.jobs.firstIndex(where:{$0.id==id}){inferenceSession.jobs[i].state="Cancelled";inferenceSession.jobs[i].text="Local generation cancelled."}
      status="Local generation cancelled";saveInference();return
     }
     if let i=inferenceSession.jobs.firstIndex(where:{$0.id==id}) {inferenceSession.jobs[i].state="Failed";inferenceSession.jobs[i].text=error.localizedDescription}
     self.error=error.localizedDescription;status="Local generation failed";saveInference()
    }
   }
  }catch{self.error=error.localizedDescription}
 }
 func acceptLocalResult(_ id:String,data:Data) throws {
  guard let i=inferenceSession.jobs.firstIndex(where:{$0.id==id}),let result=try JSONSerialization.jsonObject(with:data) as? [String:Any],result["request_id"] as? String==id else{throw Failure.message("Local result does not match this request.")}
  let job=inferenceSession.jobs[i]
  guard job.backend=="saved_peers",!["Complete","Discarded","Cancelled"].contains(job.state) else{return}
  if result["status"] as? String=="complete" {
   let text=result["text"] as? String ?? ""
   if job.mode=="chat" {inferenceSession.messages.append(ChatMessage(role:"user",content:job.prompt));inferenceSession.messages.append(ChatMessage(role:"assistant",content:text.isEmpty ? "[No text generated]":text));if inferenceSession.draft==job.prompt{inferenceSession.draft=""}}
   inferenceSession.jobs[i].state="Complete";inferenceSession.jobs[i].text=text;status="Local generation complete"
  }else{inferenceSession.jobs[i].state="Failed";inferenceSession.jobs[i].text=result["error"] as? String ?? "Local generation failed";status="Local generation failed"}
  inferenceSession.jobs[i].details=String(decoding:data,as:UTF8.self);saveInference()
 }
 func fetchLocalResult(_ id:String){guard let job=inferenceSession.jobs.first(where:{$0.id==id}) else{return};do{try acceptLocalResult(id,data:Data(contentsOf:URL(fileURLWithPath:job.output)))}catch{self.error=error.localizedDescription}}
 func cancelLocalGeneration(){localProcess?.cancel();status="Stopping local generation…"}
}

