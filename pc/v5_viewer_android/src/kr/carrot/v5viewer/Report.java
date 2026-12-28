package kr.carrot.v5viewer;

import android.content.*;
import android.net.*;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.*;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.zip.*;
import javax.net.ssl.HttpsURLConnection;
import org.json.*;

/** CarrotCast private receipt service, file manifest v4 and compressed transport v5. */
final class Report {
    private static final String ENDPOINT="https://script.google.com/macros/s/AKfycbxYAVtuha7McEk7FXYR16dqROU3MgDhBuyTR4LvgAxIh-6urwNkjrjcbYs0_ApXyJtJ/exec";
    private static final int CHUNK=56000,MAX_BATCH=735000,MAX_GROUP=4*1024*1024;
    private final JSONArray files=new JSONArray(),batches=new JSONArray();
    private JSONArray batch=new JSONArray();
    private int length=2,total=0;
    private final ZipOutputStream zip;
    private Report(ZipOutputStream out){zip=out;}
    static byte[] bytes(String text){return text.getBytes(StandardCharsets.UTF_8);}
    static String sha(byte[] bytes)throws Exception{return hash("SHA-256",bytes);}
    private static String hash(String algorithm,byte[] data)throws Exception{
        MessageDigest digest=MessageDigest.getInstance(algorithm);
        if(algorithm.equals("SHA-1"))digest.update(bytes("blob "+data.length+"\0"));
        StringBuilder b=new StringBuilder();
        for(byte n:digest.digest(data))b.append(Character.forDigit((n>>4)&15,16)).append(Character.forDigit(n&15,16));
        return b.toString();
    }
    static byte[] read(InputStream input,int limit)throws IOException{
        try(InputStream in=input;ByteArrayOutputStream out=new ByteArrayOutputStream()){
            int n;byte[] block=new byte[8192];
            while((n=in.read(block))!=-1){
                if(out.size()+n>limit)throw new IOException("응답 크기 초과");
                out.write(block,0,n);
            }return out.toByteArray();
        }
    }
    private static byte[] gzip(byte[] data)throws IOException{
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        try(GZIPOutputStream gz=new GZIPOutputStream(out)){gz.write(data);}
        return out.toByteArray();
    }
    private void entry(String name,byte[] data)throws IOException{
        zip.putNextEntry(new ZipEntry(name));zip.write(data);zip.closeEntry();
    }
    private void flush()throws Exception{
        if(batch.length()==0)return;
        byte[] plain=bytes(batch.toString());
        if(plain.length>786432)throw new IOException("묶음 크기 초과");
        entry(batches.length()+".gz",gzip(plain));
        batches.put(new JSONObject().put("sha256",sha(plain)).put("bytes",plain.length).put("count",batch.length()));
        batch=new JSONArray();length=2;
    }
    private void add(String name,String text)throws Exception{
        byte[] raw=bytes(text);
        total+=raw.length;
        if(total>64*1024*1024)throw new IOException("전송 크기 초과");
        JSONArray segments=new JSONArray();
        for(int pos=0;pos<text.length();){
            int end=Math.min(pos+CHUNK,text.length());
            if(end<text.length()&&Character.isHighSurrogate(text.charAt(end-1)))end--;
            String piece=text.substring(pos,end);pos=end;
            byte[] part=bytes(piece);
            String path=String.format(Locale.US,"06-driving/%05d-%04d.txt",files.length(),segments.length());
            JSONObject item=new JSONObject().put("path",path).put("text",piece);
            int cost=bytes(item.toString()).length+1;
            if(length+cost>MAX_BATCH)flush();
            segments.put(new JSONObject().put("path",path).put("batch",batches.length()).put("bytes",part.length)
                    .put("sha256",sha(part)).put("git_sha1",hash("SHA-1",part)));
            batch.put(item);length+=cost;
        }
        files.put(new JSONObject().put("name",name).put("source_bytes",raw.length).put("text_chars",text.length())
              .put("text_sha256",sha(raw)).put("utf8_repaired",false).put("category","06-driving")
              .put("bytes",raw.length).put("segments",segments));
    }
    static void prepare(File dest,List<File> snapshots,String ticket,String nonce,long created)throws Exception{
        try(ZipOutputStream out=new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(dest)))){
            Report report=new Report(out);
            boolean synthetic=false;
            for(File f:snapshots){
                try(BufferedReader reader=new BufferedReader(new FileReader(f))){
                    String first=reader.readLine();
                    if(first!=null && first.contains("\"fixture\":true"))synthetic=true;
                }
            }
            report.add("설명.txt","CARROT-V5-"+ticket+"\nCARROT 조향보조 · v5 경로 비교 및 조향 기록\n"+
                    (synthetic?"모의 데이터 포함 · 기능 시험용\n":"")+"전송된 파일은 시간순 JSONL을 gzip 압축 후 Base64로 인코딩했습니다.\n");
            for(File f:snapshots){
                byte[] raw=read(new FileInputStream(f),Journal.BLOCK+131072);
                report.add(f.getName()+".gz.b64",Base64.getEncoder().encodeToString(gzip(raw)));
            }
            report.flush();
            JSONObject manifest=new JSONObject().put("schema",4).put("created_at_ms",created).put("nonce",nonce)
                    .put("normalization","legacy-sanitized-utf8-v1").put("files",report.files)
                    .put("batches",report.batches).put("text_bytes",report.total);
            report.entry("manifest.json",bytes(manifest.toString()));
            report.entry("ticket.txt",bytes(ticket));
        }
    }
    interface Sender {JSONObject post(byte[] body)throws Exception;}
    interface Progress {void onProgress(String value);}
    static String deliver(File file,SharedPreferences prefs,Sender sender,Progress status)throws Exception{
        try(ZipFile z=new ZipFile(file)){
            byte[] raw=read(z.getInputStream(z.getEntry("manifest.json")),4194304);
            String id=sha(raw),manifest=new String(raw,StandardCharsets.UTF_8);
            String ticket=new String(read(z.getInputStream(z.getEntry("ticket.txt")),6),StandardCharsets.UTF_8);
            if(!ticket.matches("[0-9]{6}"))throw new IOException("접수 정보 확인 실패");
            JSONArray batches=new JSONObject(manifest).getJSONArray("batches");
            int total=batches.length();
            String receipt="CC-"+id.substring(0,16);
            if(receipt.equals(prefs.getString("full","")))return prefs.getString("receipt","");
            int index=id.equals(prefs.getString("uploadId",""))?prefs.getInt("next",0):0;
            if(index<0||index>=total)index=0;
            while(index<total){
                JSONObject payload=new JSONObject().put("schema",5).put("id",id).put("start",index);
                if(index==0)payload.put("manifest_json",manifest);
                JSONArray parts=new JSONArray();int end=index,wire=raw.length;
                while(end<total&&end-index<8){
                    byte[] zipped=read(z.getInputStream(z.getEntry(end+".gz")),820000);
                    if(wire+2*zipped.length>MAX_GROUP&&end>index)break;
                    byte[] plain=read(new GZIPInputStream(new ByteArrayInputStream(zipped)),786432);
                    if(!sha(plain).equals(batches.getJSONObject(end).getString("sha256")))throw new IOException("저장된 로그 무결성 확인 실패");
                    parts.put(new JSONObject().put("index",end).put("data_gzip",Base64.getEncoder().encodeToString(zipped)));
                    end++;wire+=2*zipped.length;
                }
                status.onProgress("전송 중 · "+(index+1)+"–"+end+" / "+total);
                byte[] body=bytes(payload.put("parts",parts).toString());
                if(body.length>8388608)throw new IOException("전송 묶음 크기 초과");
                JSONObject ack=sender.post(body);
                if(!ack.optBoolean("ok")||!id.equals(ack.optString("id"))||!receipt.equals(ack.optString("receipt"))||
                        ack.optInt("schema")!=5||ack.optInt("start",-1)!=index||ack.optInt("end",-1)!=end||
                        ack.optInt("total")!=total||(end==total&&!ack.optBoolean("complete"))){
                    String code=ack.optString("code");
                    if("OUT_OF_ORDER".equals(code))prefs.edit().remove("next").commit();
                    throw new IOException("RATE_LIMIT".equals(code)?"접수 한도에 도달했습니다. 나중에 다시 전송하세요.":
                        "접수 확인 실패 · 다시 누르면 이어서 전송합니다.");
                }
                if(end<total&&!prefs.edit().putString("uploadId",id).putInt("next",end).commit())throw new IOException("전송 상태 저장 실패");
                index=end;
            }
            String at=new SimpleDateFormat("yyyy-MM-dd HH:mm",Locale.KOREA).format(new Date());
            JSONArray history=new JSONArray(),previous=new JSONArray(prefs.getString("history","[]"));
            history.put(ticket+" · "+at+" · "+receipt);
            for(int j=0;j<Math.min(previous.length(),19);j++)history.put(previous.getString(j));
            if(!prefs.edit().putString("full",receipt).putString("receipt",ticket).putString("received",at+" 접수 완료")
                    .putString("history",history.toString()).remove("next").remove("uploadId").commit())throw new IOException("접수 정보 저장 실패");
            return ticket;
        }
    }
    static String submit(Context context,Journal journal,SharedPreferences prefs,Sender sender,Progress status)throws Exception{
        File base=context.getFilesDir(),pending=new File(base,"pending.zip");
        if(pending.exists()&&System.currentTimeMillis()-pending.lastModified()>7L*86400000L){
            // Renew the server's eight-day manifest window while preserving the original evidence.
            File temp=new File(base,"packing.zip");
            try(ZipFile old=new ZipFile(pending);ZipOutputStream fresh=new ZipOutputStream(new FileOutputStream(temp))){
                for(Enumeration<? extends ZipEntry> entries=old.entries();entries.hasMoreElements();){
                    ZipEntry e=entries.nextElement();
                    byte[] data=read(old.getInputStream(e),4194304);
                    if(e.getName().equals("manifest.json"))
                        data=bytes(new JSONObject(new String(data,StandardCharsets.UTF_8)).put("created_at_ms",System.currentTimeMillis()).toString());
                    fresh.putNextEntry(new ZipEntry(e.getName()));fresh.write(data);fresh.closeEntry();
                }
            }
            Files.move(temp.toPath(),pending.toPath(),java.nio.file.StandardCopyOption.ATOMIC_MOVE,java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
        if(!pending.exists()){
            File copy=new File(context.getCacheDir(),"v5-send"),temp=new File(base,"packing.zip");
            try{
                String ticket;
                do {ticket=String.format(Locale.US,"%06d",new SecureRandom().nextInt(1000000));}
                while(prefs.getString("history","").contains(ticket));
                prepare(temp,journal.snapshot(copy),ticket,UUID.randomUUID().toString().replace("-",""),System.currentTimeMillis());
                Files.move(temp.toPath(),pending.toPath(),java.nio.file.StandardCopyOption.ATOMIC_MOVE);
            }finally{Journal.clearCopies(copy);temp.delete();}
        }
        String ticket=deliver(pending,prefs,sender,status);
        pending.delete();
        return ticket;
    }
    static JSONObject post(Context app,byte[] body)throws Exception{
        ConnectivityManager cm=(ConnectivityManager)app.getSystemService(Context.CONNECTIVITY_SERVICE);
        Network net=cm.getActiveNetwork();
        URL url=new URL(ENDPOINT);
        for(int hop=0;hop<3;hop++){
            HttpsURLConnection c=(HttpsURLConnection)(net==null?url.openConnection():net.openConnection(url));
            try{
                c.setConnectTimeout(15000);c.setReadTimeout(120000);c.setInstanceFollowRedirects(false);c.setUseCaches(false);
                if(hop==0){
                    c.setDoOutput(true);c.setRequestMethod("POST");c.setRequestProperty("Content-Type","application/json; charset=utf-8");
                    c.setFixedLengthStreamingMode(body.length);
                    try(OutputStream out=c.getOutputStream()){out.write(body);}
                }
                int result=c.getResponseCode();
                if(result==302||result==303){
                    String next=c.getHeaderField("Location");if(next==null)break;
                    url=new URL(url,next);
                    if(!"https".equals(url.getProtocol())||!"script.googleusercontent.com".equals(url.getHost())||url.getUserInfo()!=null||url.getPort()!=-1)break;
                    continue;
                }
                if(result!=200)throw new IOException("접수 서버 응답 오류 "+result);
                return new JSONObject(new String(read(c.getInputStream(),8192),StandardCharsets.UTF_8));
            }finally{c.disconnect();}
        }
        throw new IOException("접수 서버 주소 확인 실패");
    }
}
