package kr.carrot.v5viewer;

import android.content.Context;
import java.io.*;
import java.nio.file.Files;
import java.util.*;
import java.util.zip.*;
import org.json.*;

/** An app-private rolling journal. The snapshot copied for upload is immutable. */
final class Journal {
    static final int BLOCK=3*1024*1024, KEEP=16;
    private final File dir;
    private File file;
    private FileOutputStream output;
    private long size;
    private String last="";
    private boolean hasData;
    private final Context app;
    Journal(Context context){
        app=context.getApplicationContext();
        dir=new File(app.getFilesDir(),"drives");
        if(!dir.isDirectory())dir.mkdir();
        hasData=files().length>0;
    }
    private File[] files(){
        File[] list=dir.listFiles(f->f.isFile()&&f.getName().matches("[0-9]{16}\\.jsonl"));
        if(list==null)return new File[0];
        Arrays.sort(list);
        return list;
    }
    private void open()throws IOException{
        File[] list=files();
        if(list.length>0 && list[list.length-1].length()<BLOCK){
            file=list[list.length-1];
        }else{
            long seq=list.length==0?1:Long.parseLong(list[list.length-1].getName().substring(0,16))+1;
            file=new File(dir,String.format(Locale.US,"%016d.jsonl",seq));
            if(!file.createNewFile())throw new IOException("journal");
            for(int i=0;i<=list.length-KEEP;i++)Files.delete(list[i].toPath());
        }
        size=file.length();output=new FileOutputStream(file,true);
    }
    synchronized void record(JSONObject frame,byte[] raw,int elapsed,long received,String transport)throws Exception{
        if(!app.getSharedPreferences("comma-v5",0).getBoolean("collect",true))return;
        JSONObject events=frame.optJSONObject("events"),data=frame.optJSONObject("data");
        boolean rows=false;
        if(events!=null)for(String topic:new String[]{"carState","carOutput","carControl","controlsState"}){
            JSONArray values=events.optJSONArray(topic);
            if(values!=null&&values.length()>0)rows=true;
        }
        if(data==null&&!rows)return;
        String identity=frame.optString("boot")+"/"+(events!=null?events.optLong("at_ns"):data.optLong("model_ns"))+"/"+frame.optString("state");
        if(identity.equals(last))return;
        if(output==null)open();
        String prefix="{\"received_ms\":"+received+",\"elapsed_ms\":"+elapsed+",\"transport\":\""+transport+"\",\"snapshot\":";
        byte[] head=Report.bytes(prefix);
        byte[] entry=new byte[head.length+raw.length+2];
        System.arraycopy(head,0,entry,0,head.length);
        System.arraycopy(raw,0,entry,head.length,raw.length);
        entry[entry.length-2]='}';entry[entry.length-1]='\n';output.write(entry);
        size+=head.length+raw.length+2;last=identity;hasData=true;
        if(size>=BLOCK)close();
    }
    synchronized void close(){
        if(output!=null)try{output.close();}catch(IOException ignored){}
        output=null;
    }
    synchronized boolean available(){return hasData;}
    synchronized List<File> snapshot(File dest)throws IOException{
        close();
        if(!dest.exists()&&!dest.mkdir())throw new IOException("snapshot");
        List<File> result=new ArrayList<>();
        for(File source:files()){
            if(source.length()==0)continue;
            File target=new File(dest,source.getName());
            Files.copy(source.toPath(),target.toPath(),java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            result.add(target);
        }
        if(result.isEmpty())throw new IOException("기록된 주행 데이터가 없습니다.");
        return result;
    }
    void export(OutputStream output)throws Exception{
        File tmp=new File(app.getCacheDir(),"v5-export");
        try(ZipOutputStream zip=new ZipOutputStream(output)){
            for(File file:snapshot(tmp)){
                zip.putNextEntry(new ZipEntry(file.getName()));
                Files.copy(file.toPath(),zip);zip.closeEntry();
            }
        }finally{clearCopies(tmp);}
    }
    static void clearCopies(File tmp){
        File[] files=tmp.listFiles();
        if(files!=null)for(File f:files)if(f.getName().matches("[0-9]{16}\\.jsonl"))f.delete();
        tmp.delete();
    }
}
