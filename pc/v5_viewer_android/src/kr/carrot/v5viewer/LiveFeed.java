package kr.carrot.v5viewer;

import android.os.SystemClock;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import org.json.*;

/** One foreground connection. There is never a backlog of requests or UI frames. */
final class LiveFeed implements AutoCloseable {
    interface Sink {
        void frame(String json,long started,boolean instruments,boolean interrupts);
        void unavailable();
        void recordingError();
    }
    private static final String PROTOCOL="carrot-turnlab-view-v1";
    private static final int LIMIT=65536;
    private final String host;
    private final boolean collect;
    private final Journal journal;
    private final Sink sink;
    private final ScheduledExecutorService clock=Executors.newSingleThreadScheduledExecutor();
    private final ThreadPoolExecutor polls=new ThreadPoolExecutor(0,3,5,TimeUnit.SECONDS,
        new SynchronousQueue<>(),new ThreadPoolExecutor.DiscardPolicy());
    private final ThreadPoolExecutor writer=new ThreadPoolExecutor(1,1,0,TimeUnit.SECONDS,
        new ArrayBlockingQueue<>(32));
    private final Set<HttpURLConnection> open=ConcurrentHashMap.newKeySet();
    private volatile boolean stopped;
    private long nextId,accepted;
    private int failures;
    private boolean warned;

    LiveFeed(String host,boolean collect,Journal journal,Sink sink){
        if(!host.equals(Address.origin(host)))throw new IllegalArgumentException("Comma address");
        this.host=host;this.collect=collect;this.journal=journal;this.sink=sink;
    }
    void start(){clock.execute(this::run);}
    private HttpURLConnection connect(String path)throws IOException{
        HttpURLConnection c=(HttpURLConnection)new URL(host+path).openConnection(Proxy.NO_PROXY);
        c.setConnectTimeout(1100);c.setReadTimeout(3500);c.setInstanceFollowRedirects(false);c.setUseCaches(false);
        c.setRequestProperty("Cache-Control","no-cache");
        open.add(c);
        if(stopped){open.remove(c);throw new InterruptedIOException();}
        return c;
    }
    private void run(){
        // Older Commas still have the snapshot endpoint. Pace requests from a
        // clock independent of WebView, prior RTT and journal writes. Never queue.
        int attempts=0;
        while(!stopped){
            try{
                if(!stream())break;
                attempts=0;
            }catch(Exception error){
                if(stopped)return;
                if(++attempts>=2)break;
            }
        }
        if(!stopped)clock.scheduleWithFixedDelay(()->{
            long id=++nextId;
            polls.execute(()->poll(id));
        },0,50,TimeUnit.MILLISECONDS);
    }
    private static final class Lines {
        final byte[] buffer=new byte[LIMIT+1];
        int pos,end;
        byte[] read(InputStream in)throws IOException{
            if(pos>0){
                System.arraycopy(buffer,pos,buffer,0,end-pos);
                end-=pos;pos=0;
            }
            for(;;){
                while(pos<end)if(buffer[pos++]=='\n')return Arrays.copyOf(buffer,pos-1);
                if(end==buffer.length)throw new IOException("stream line too long");
                int n=in.read(buffer,end,buffer.length-end);
                if(n<0){if(end==0)return null;throw new EOFException();}
                end+=n;
            }
        }
    }
    // Open the pooled HTTP socket with a small, non-live reply. TCP setup,
    // network binding and route discovery must not age every later sample.
    private void warmConnection()throws Exception{
        HttpURLConnection c=connect("/api/turnlab/info");
        boolean complete=false;
        try{
            c.setRequestProperty("Accept-Encoding","identity");
            if(c.getResponseCode()!=200)throw new IOException("identity");
            byte[] raw=Report.read(c.getInputStream(),LIMIT);
            complete=true;
            if(!ViewProbe.identity(new String(raw,StandardCharsets.UTF_8),7000))throw new IOException("protocol");
        }finally{
            open.remove(c);
            if(!complete)c.disconnect();
        }
    }
    private boolean stream()throws Exception{
        warmConnection();
        HttpURLConnection c=connect("/api/turnlab/stream");
        try{
            c.setRequestProperty("X-Turnlab-Journal",collect?"1":"0");
            c.setRequestProperty("X-Turnlab-Instruments","1");
            c.setRequestProperty("X-Turnlab-Meter-Ms","10");
            c.setRequestProperty("Accept","application/x-ndjson");
            c.setRequestProperty("Accept-Encoding","identity");
            long began=SystemClock.elapsedRealtime(),previous=-1;
            if(c.getResponseCode()!=200||!"application/x-ndjson".equals(c.getContentType()))return false;
            Lines lines=new Lines();
            try(InputStream in=c.getInputStream()){
                while(!stopped){
                    byte[] row=lines.read(in);
                    if(row==null)return previous>=28000;
                    JSONArray pair=new JSONArray(new String(row,StandardCharsets.UTF_8));
                    long offset=pair.getLong(0),now=SystemClock.elapsedRealtime();
                    if(offset<0||offset<previous||offset>34000||offset>now-began+5)throw new IOException("clock");
                    previous=offset;
                    // Subtract only the server's elapsed stream time. Keep setup,
                    // in-flight and buffered time plus a margin for clock drift.
                    long started=began+offset-5;
                    // Drain startup bursts without redisplaying a late sample.
                    JSONObject value=pair.getJSONObject(1);
                    if(now-started<=550)publish(++nextId,value,started);
                    else if(offset>1000)throw new SocketTimeoutException("delayed stream");
                    // Only complete model frames are paired with a diagnostic line.
                    if(collect&&!"instruments".equals(value.optString("state"))){
                        byte[] raw=lines.read(in);
                        if(raw==null)throw new EOFException();
                        record(raw,started,"stream");
                    }
                }
            }
            return false;
        }finally{open.remove(c);c.disconnect();}
    }
    private void poll(long id){
        HttpURLConnection c=null;
        try{
            c=connect("/api/turnlab/state");
            long t=SystemClock.elapsedRealtime();
            if(c.getResponseCode()!=200)throw new IOException();
            byte[] raw=Report.read(c.getInputStream(),LIMIT);
            // Fully consumed responses can reuse the platform's pooled socket.
            open.remove(c);c=null;
            JSONObject value=new JSONObject(new String(raw,StandardCharsets.UTF_8));
            if(!PROTOCOL.equals(value.optString("protocol")))throw new IOException();
            // A concurrent request may find the single Comma reader busy.
            if(value.optString("boot").isEmpty()&&"input_unavailable".equals(value.optString("reason")))return;
            value.remove("comparison");
            JSONObject events=value.optJSONObject("events");
            value.remove("events");
            if(value.isNull("vehicle")&&events!=null&&events.optInt("schema")==1){
                JSONArray rows=events.optJSONArray("carState");
                if(rows!=null&&rows.length()>0)value.put("events",new JSONObject().put("schema",1)
                    .put("at_ns",events.opt("at_ns")).put("carState",new JSONArray().put(rows.opt(rows.length()-1))));
            }
            publish(id,value,t);
            if(collect)record(raw,t,"snapshot");
        }catch(Exception error){
            synchronized(this){
                if(!stopped&&id>accepted&&++failures==3)sink.unavailable();
            }
        }finally{if(c!=null){open.remove(c);c.disconnect();}}
    }
    private synchronized void publish(long id,JSONObject value,long started)throws Exception{
        if(!PROTOCOL.equals(value.optString("protocol")))throw new IOException();
        if(stopped||id<=accepted)return;
        failures=0;accepted=id;
        JSONObject v=value.optJSONObject("vehicle");
        boolean interrupts=v==null||!Boolean.TRUE.equals(v.opt("lat_active"))||
            !Boolean.FALSE.equals(v.opt("override"))||v.optInt("control_valid_for_ms",100)<=0;
        sink.frame(value.toString(),started,"instruments".equals(value.optString("state")),interrupts);
    }
    private void record(byte[] raw,long started,String transport){
        if(stopped)return;
        long received=System.currentTimeMillis();
        int elapsed=(int)(SystemClock.elapsedRealtime()-started);
        try{
            writer.execute(()->{
                if(stopped)return;
                try{
                    JSONObject value=new JSONObject(new String(raw,StandardCharsets.UTF_8));
                    if(PROTOCOL.equals(value.optString("protocol")))
                        journal.record(value,raw,elapsed,received,transport);
                }catch(Exception error){warn();}
            });
        }catch(RejectedExecutionException full){warn();}
    }
    private synchronized void warn(){
        if(!stopped&&!warned){warned=true;sink.recordingError();}
    }
    @Override public void close(){
        stopped=true;clock.shutdownNow();polls.shutdownNow();writer.shutdownNow();
        if(!open.isEmpty())new Thread(()->{
            for(HttpURLConnection c:open)c.disconnect();
        },"v5-close").start();
    }
}
