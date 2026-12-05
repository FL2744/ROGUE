import Foundation
import SwiftUI
import AppKit

func quote(_ s:String)->String {"'"+s.replacingOccurrences(of:"'",with:"'\\''")+"'"}
func valid(_ value:String,_ pattern:String)->Bool {value.range(of:pattern,options:.regularExpression) != nil}
struct Profile:Codable {
 var host="tinkercliffs1.arc.vt.edu",user="",account="",partition="a100_normal_q",root="",data="",module="",walltime="04:00:00",cpus="8",memory="64",steps="100",seq="256",batch="1",accum="1",phase="Warm-up",branch="0",initModel="runs/warmup/export",resume="",model="runs/merged",prompt="The purpose of scientific research is",tokens="32",strength="0",budget="0.2",basis="runs/caa.json",pairFile="source/configs/contrastive-pairs.json",jobID="",runName="warmup",evalBatches="10",datasetRevision="9bb295ddab0e05d785b879661af7260fed5140fc",maxDataTokens="10000000",overlap="0",appearance="System"
}
@MainActor final class Workspace:ObservableObject {
 @Published var p=Profile();@Published var tab="Connection";@Published var log="";@Published var script="";@Published var busy=false;@Published var status="Ready";@Published var error="";@Published var prepared="";@Published var preview=false
 @Published var inferenceSession=InferenceSession(); var pendingInferenceID:String?
 @Published var localGeneration=LocalGenerationSettings()
 @Published var peerPasswords:[UUID:String]=[:]
 var localProcess:ProcessControl?
 lazy var peerStore=PeerStore(directory:support)
 let support:URL
 init(supportOverride:URL?=nil){support=supportOverride ?? FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0].appendingPathComponent("ROGUE");try? FileManager.default.createDirectory(at:support,withIntermediateDirectories:true);if let data=try? Data(contentsOf:support.appendingPathComponent("profile.json")),let value=try? JSONDecoder().decode(Profile.self,from:data){p=value};if let data=try? Data(contentsOf:support.appendingPathComponent("inference.json")),let value=try? JSONDecoder().decode(InferenceSession.self,from:data){inferenceSession=value};if let data=try? Data(contentsOf:support.appendingPathComponent("local-generation.json")),let value=try? JSONDecoder().decode(LocalGenerationSettings.self,from:data){localGeneration=value};for i in inferenceSession.jobs.indices where inferenceSession.jobs[i].state=="Running"{inferenceSession.jobs[i].state="Interrupted"};let args=CommandLine.arguments;if let i=args.firstIndex(of:"--preview-tab"),args.count>i+1{tab=args[i+1]};if let i=args.firstIndex(of:"--preview-appearance"),args.count>i+1{p.appearance=args[i+1]}}
 func save(){saveInference();do{try JSONEncoder().encode(p).write(to:support.appendingPathComponent("profile.json"),options:.atomic);status="Profile saved"}catch{self.error=error.localizedDescription}}
 func exportLog(){let panel=NSSavePanel();panel.nameFieldStringValue="ROGUE-session.log";if panel.runModal() == .OK,let url=panel.url{do{try log.write(to:url,atomically:true,encoding:.utf8)}catch{self.error=error.localizedDescription}}}
 func exportScript(){let panel=NSSavePanel();panel.nameFieldStringValue="rogue.sbatch";if panel.runModal() == .OK,let url=panel.url{do{try script.write(to:url,atomically:true,encoding:.utf8)}catch{self.error=error.localizedDescription}}}
 func checked() throws {
  guard valid(p.host,"^[A-Za-z0-9][A-Za-z0-9.-]*$"),valid(p.user,"^[A-Za-z0-9_][A-Za-z0-9_.-]*$") else{throw Failure.message("Enter a valid SSH host and username.")}
 }
 func resources() throws {
  try checked();guard valid(p.account,"^[A-Za-z0-9_-]+$"),valid(p.partition,"^[A-Za-z0-9_-]+$"),valid(p.walltime,"^[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]$"),let cpu=Int(p.cpus),(1...128).contains(cpu),let mem=Int(p.memory),(1...2048).contains(mem),p.root.hasPrefix("/"),!p.root.contains("\n") else{throw Failure.message("Set an account, absolute workspace, and valid Slurm resources.")}
  if !p.module.isEmpty && !valid(p.module,"^[A-Za-z0-9_./+-]+$"){throw Failure.message("Invalid module name.")}
 }
 func remote(_ code:String, completion:((String)->Void)?=nil){
  guard !busy else{return};do{try checked()}catch{self.error=error.localizedDescription;return};save();busy=true;status="Running SSH command…";log+="\n--- \(Date()) ---\n"
  let args=["-o","ConnectTimeout=20","-o","ServerAliveInterval=15","-o","ServerAliveCountMax=3","-o","StrictHostKeyChecking=ask","-l",p.user,p.host,"bash -l -s"]
  let helper=Bundle.main.resourceURL!.appendingPathComponent("ROGUEAskpass").path
  Task{do{let r=try await Subprocess.run("/usr/bin/ssh",args,input:Data(code.utf8),environment:["SSH_ASKPASS":helper,"SSH_ASKPASS_REQUIRE":"force","DISPLAY":":0"],timeout:900);log+=r.output+r.error;if r.status==0{completion?(r.output)};status=r.status==0 ? "Completed":"SSH command exited \(r.status)";if r.status != 0{error="Remote command failed. See Logs for details."}}catch{self.error=error.localizedDescription;log+=error.localizedDescription};busy=false}
 }
 func connect(){remote("set -e\nhostname\nwhoami\ncommand -v sbatch\nquota\n")}
 func inspect(){remote("sinfo -o '%P %a %l %G'\nsacctmgr show association user=\"$USER\" format=Account,Partition,QOS -n\nmodule spider Python 2>&1 | head -60\n")}
 func jobs(){remote("squeue -u \"$USER\" -o '%.18i %.14j %.10T %.12M %.30R'\nsacct -u \"$USER\" --starttime today --format=JobID,JobName,State,Elapsed,ExitCode -n\n")}
 func cancelJob(){guard valid(p.jobID,"^[0-9]+$") else{error="Enter a numeric job ID.";return};let alert=NSAlert();alert.messageText="Cancel Slurm job \(p.jobID)?";alert.informativeText="This stops the job. Training attempts a checkpoint when it receives a termination signal; abrupt failures still require the last saved checkpoint.";alert.addButton(withTitle:"Cancel job");alert.addButton(withTitle:"Keep running");if alert.runModal() == .alertFirstButtonReturn{remote("scancel "+quote(p.jobID)+"\n")}}
 func tail(){guard valid(p.jobID,"^[0-9]+$"),p.root.hasPrefix("/") else{error="Set workspace and numeric job ID.";return};remote("tail -n 160 -- "+quote(p.root+"/rogue-"+p.jobID+".out")+"\n")}
 func header(_ name:String)->String {
  """
  #!/bin/bash
  #SBATCH --job-name=rogue-\(name)
  #SBATCH --account=\(p.account)
  #SBATCH --partition=\(p.partition)
  #SBATCH --nodes=1
  #SBATCH --ntasks=1
  #SBATCH --gres=gpu:1
  #SBATCH --cpus-per-task=\(p.cpus)
  #SBATCH --mem=\(p.memory)G
  #SBATCH --time=\(p.walltime)
  #SBATCH --signal=USR1@120
  #SBATCH --output=rogue-%j.out
  set -euo pipefail
  \(p.module.isEmpty ? "" : "module load "+quote(p.module))
  export HF_HOME=\(quote(p.root+"/cache/huggingface"))
  export OMP_NUM_THREADS=\(p.cpus)
  
  """
 }
 func path(_ value:String)->String {value.hasPrefix("/") ? value:p.root+"/"+value}
 func cli(_ args:[String])->String {"srun "+([p.root+"/venv/bin/python","-m","rogue.cli"]+args).map(quote).joined(separator:" ")+"\n"}
 func prepare(_ action:String){
  do{try resources();pendingInferenceID=nil;var body="cd "+quote(p.root+"/source")+"\n";let cfg=p.root+"/source/configs/rogue-100m.json"
   switch action {
   case "Install":
    body="""
    mkdir -p \(quote(p.root))
    if [ ! -e \(quote(p.root+"/source")) ]; then
      GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/will-taggart/ROGUE \(quote(p.root+"/source"))
    fi
    bash \(quote(p.root+"/source/scripts/bootstrap_arc.sh")) \(quote(p.root))
    
    """
   case "Prepare corpus":
    guard p.data.hasPrefix("/"),valid(p.datasetRevision,"^[a-f0-9]{40}$"),let cap=Int(p.maxDataTokens),cap>=0,let overlap=Double(p.overlap),(0...1).contains(overlap) else{throw Failure.message("Set absolute corpus path, pinned dataset commit, token cap and overlap 0–1.")}
    body+=cli(["prepare","--config",cfg,"--revision",p.datasetRevision,"--output",p.data,"--max-tokens",p.maxDataTokens,"--overlap",p.overlap])
   case "Train":
    guard valid(p.runName,"^[A-Za-z0-9_-]+$"),p.data.hasPrefix("/"),let steps=Int(p.steps),steps>0,let seq=Int(p.seq),(1...1024).contains(seq),let batch=Int(p.batch),batch>0,let accum=Int(p.accum),accum>0 else{throw Failure.message("Set run name, corpus path and positive training dimensions.")}
    var args=["train","--config",cfg,"--data",p.data+"/warmup.bin","--output",p.root+"/runs/"+p.runName,"--steps",p.steps,"--seq",p.seq,"--batch",p.batch,"--accum",p.accum,"--device","cuda","--bf16","--threads",p.cpus,"--save-every","100"]
    if p.phase=="Independent worker"{guard let branch=Int(p.branch),(0...3).contains(branch) else{throw Failure.message("Choose worker 0–3.")};args[4]=p.data+"/branch-"+p.branch+".bin";args += ["--init",path(p.initModel),"--branch",p.branch]}
    if !p.resume.isEmpty{args += ["--resume",path(p.resume)]};body+=cli(args)
   case "Merge workers":
    body+=cli(["merge","--base",path(p.initModel),"--output",path(p.model),"--workers"]+(0..<4).map{"\($0)="+p.root+"/runs/branch-\($0)/export"})
   case "Calibrate CAA":
    body+=cli(["calibrate","--model",path(p.model),"--pairs",path(p.pairFile),"--output",path(p.basis),"--device","cuda"])
   case "Test TLS":
    body+="srun "+[p.root+"/venv/bin/python",p.root+"/source/scripts/tls_demo.py","--model",path(p.model),"--prompt",p.prompt,"--output",p.root+"/runs/tls-"+UUID().uuidString+".json","--device","cuda"].map(quote).joined(separator:" ")+"\n"
   case "Generate","Evaluate":
    guard let strength=Double(p.strength),strength.isFinite,abs(strength)<=10,let budget=Double(p.budget),(0...2).contains(budget) else{throw Failure.message("Set finite strength −10…10 and budget 0…2.")}
    var args=[action=="Generate" ? "generate":"evaluate","--model",path(p.model),"--device","cuda","--strength",p.strength,"--budget",p.budget]
    if strength != 0{args += ["--basis",path(p.basis)]}
    if action=="Generate"{guard let n=Int(p.tokens),(1...512).contains(n) else{throw Failure.message("Choose 1–512 output tokens.")};args += ["--prompt",p.prompt,"--max-tokens",p.tokens]}
    else {guard let n=Int(p.evalBatches),n>0,p.data.hasPrefix("/") else{throw Failure.message("Set corpus path and positive evaluation batches.")};args += ["--data",p.data+"/validation.bin","--seq",p.seq,"--batches",p.evalBatches,"--output",p.root+"/runs/evaluation-"+UUID().uuidString+".json"]}
    body+=cli(args)
   default:throw Failure.message("Unknown action")
   }
   script=header(action.lowercased().replacingOccurrences(of:" ",with:"-"))+body;prepared=action;preview=true;save()
  }catch{self.error=error.localizedDescription}
 }
 func submit(){guard !script.isEmpty else{return};let payload=Data(script.utf8).base64EncodedString();let root=p.root;let inferenceID=pendingInferenceID
  remote("set -euo pipefail\nmkdir -p "+quote(root)+"\ncd "+quote(root)+"\njobfile=$(mktemp rogue-XXXXXX.sbatch)\nprintf %s "+quote(payload)+" | base64 --decode > \"$jobfile\"\nsbatch --parsable \"$jobfile\"\n"){output in
   if let job=output.split(separator:"\n").map({String($0).components(separatedBy:";")[0]}).last(where:{valid($0,"^[0-9]+$")}) {
    self.p.jobID=job;self.save()
    if let id=inferenceID,let i=self.inferenceSession.jobs.firstIndex(where:{$0.id==id}){self.inferenceSession.jobs[i].jobID=job;self.inferenceSession.jobs[i].state="Submitted";self.saveInference()}
   }
  };preview=false;pendingInferenceID=nil;if inferenceID==nil{tab="Jobs + logs"}
 }
 enum Failure:LocalizedError {case message(String);var errorDescription:String?{if case .message(let s)=self{return s};return nil}}
}
