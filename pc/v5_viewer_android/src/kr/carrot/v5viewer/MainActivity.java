package kr.carrot.v5viewer;

import android.app.*;
import android.content.*;
import android.graphics.Color;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.webkit.*;
import android.widget.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.*;

/** Only signed local assets may request app actions. The Comma settings page has its own WebView. */
public final class MainActivity extends Activity {
    private static final String LOCAL="https://viewer.invalid";
    private static final int NAVY=0xff0b1824,EXPORT=42;
    private static final AtomicBoolean sending=new AtomicBoolean();
    static boolean uploading(){return sending.get();}
    private static volatile String progress="";
    private static volatile Report.State transfer;
    private static volatile long startedAt;
    private static volatile java.lang.ref.WeakReference<MainActivity> foreground=new java.lang.ref.WeakReference<>(null);
    private String updateNote="";
    private int notified;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private SharedPreferences prefs;
    private FrameLayout root;
    private WebView page,carrot;
    private ModelDialog models;
    private boolean cloudChecked;
    private AppUpdate updater;
    private LinearLayout panel;
    private Journal journal;
    private volatile String origin;
    private volatile boolean paused=true;
    private volatile int epoch;
    private LiveFeed feed;
    private Presenter presenter;
    private long lastSnapshot;
    private boolean choosing;
    private String message="";
    private LanScanner.Cancellation scan;
    private final Runnable retry=()->{if(!paused&&origin==null&&scan==null&&!choosing&&prefs.getBoolean("auto",true))discover(false,null);};
    private int dp(int v){return Math.round(v*getResources().getDisplayMetrics().density);}

    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs=getSharedPreferences("comma-v5",0);journal=new Journal(this);
        root=new FrameLayout(this);root.setBackgroundColor(NAVY);
        root.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());return i;
        });
        setContentView(root);page=browser();
        page.setWebViewClient(new WebViewClient(){
            @Override public WebResourceResponse shouldInterceptRequest(WebView v,WebResourceRequest r){
                if(!r.getMethod().equals("GET"))return noContent(403);
                String url=r.getUrl().toString();
                try{
                    if(url.equals(LOCAL+"/turnlab/"))return asset("viewer.html","text/html");
                    if(url.equals(LOCAL+"/turnlab/assets/viewer.css"))return asset("viewer.css","text/css");
                    if(url.equals(LOCAL+"/turnlab/assets/viewer.mjs"))return asset("viewer.mjs","text/javascript");
                    if(url.equals(LOCAL+"/turnlab/assets/phone.css"))return asset("phone.css","text/css");
                }catch(Exception ignored){return noContent(503);}
                return noContent(403);
            }
            @Override public boolean shouldOverrideUrlLoading(WebView v,WebResourceRequest r){
                Uri u=r.getUrl();
                if(r.isForMainFrame()&&u.toString().startsWith(LOCAL+"/app/"))
                    action(u.getLastPathSegment(),u.getQueryParameter("v"));
                return true;
            }
            @Override public void onPageFinished(WebView v,String url){
                if(url.equals(LOCAL+"/turnlab/")){
                    // The shared page renders the latest measurement at vsync.
                    v.evaluateJavascript("document.querySelector('#models small').textContent='PC 새 결과 확인 · GitHub · 날짜별 롤백';"+
                        "Object.assign(document.querySelector('.wheel').style,{transition:'none',filter:'none'})",null);
                    try{
                        v.evaluateJavascript(new String(Report.read(getAssets().open("phone.js"),65536),java.nio.charset.StandardCharsets.UTF_8),null);
                    }catch(IOException ignored){}
                    update(false,false);
                }
            }
        });
        root.addView(page,new FrameLayout.LayoutParams(-1,-1));
        page.loadUrl(LOCAL+"/turnlab/");
    }
    private WebView browser(){
        WebView v=new WebView(this);v.setBackgroundColor(NAVY);
        WebSettings s=v.getSettings();s.setJavaScriptEnabled(true);s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);s.setAllowContentAccess(false);s.setSupportMultipleWindows(false);
        s.setJavaScriptCanOpenWindowsAutomatically(false);s.setCacheMode(WebSettings.LOAD_NO_CACHE);
        v.setWebChromeClient(new WebChromeClient());return v;
    }
    private WebResourceResponse asset(String file,String mime)throws IOException{
        Map<String,String> headers=new HashMap<>();headers.put("Cache-Control","no-store");
        headers.put("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-src 'none'");
        return new WebResourceResponse(mime,"UTF-8",200,"OK",headers,getAssets().open(file));
    }
    private WebResourceResponse noContent(int status){
        return new WebResourceResponse("application/json","UTF-8",status,"Unavailable",Collections.singletonMap("Cache-Control","no-store"),new ByteArrayInputStream(Report.bytes("{}")));
    }
    private void stopFeed(){
        presenter=null;
        if(feed!=null)feed.close();
        feed=null;
    }
    private void startFeed(){
        stopFeed();
        if(paused||origin==null)return;
        presenter=new Presenter();
        feed=new LiveFeed(origin,prefs.getBoolean("collect",true),journal,presenter);
        feed.start();
    }
    private static final class Packet {
        final String json;
        final long started;
        Packet(String json,long t){this.json=json;started=t;}
        void append(StringBuilder script,long now,long wall,boolean more){
            String quoted=JSONObject.quote(json).replace("\u2028","\\u2028").replace("\u2029","\\u2029");
            script.append("window.CarrotTurnLab&&window.CarrotTurnLab.push(JSON.parse(").append(quoted)
                .append("),").append(now-started).append(',').append(wall).append(',').append(more).append(");");
        }
    }
    // Keep the newest model and the newest measurement independently. Preserve
    // an intervening loss of control even when WebView has fallen behind.
    private final class Presenter implements LiveFeed.Sink {
        private static final int MAX_SUBMITTED=3;
        private Packet path,interruption,meter;
        private boolean posted;
        private int submitted;
        @Override public synchronized void frame(String json,long t,boolean instruments,boolean interrupts){
            Packet next=new Packet(json,t);
            if(!instruments){path=next;meter=interruption=null;}
            else if(interrupts){interruption=next;meter=null;}
            else meter=next;
            schedule();
        }
        private void schedule(){
            if((path!=null||interruption!=null||meter!=null)&&!posted&&submitted<MAX_SUBMITTED){
                posted=true;
                ui.post(()->{if(presenter==this&&!paused&&page!=null)page.postOnAnimation(this::deliver);});
            }
        }
        private synchronized void acknowledged(){
            submitted--;
            schedule();
        }
        private void deliver(){
            if(presenter!=this||paused||isDestroyed()||isFinishing())return;
            Packet full,stop,measurement;
            synchronized(this){
                posted=false;
                if(path==null&&interruption==null&&meter==null)return;
                submitted++;
                full=path;stop=interruption;measurement=meter;
                path=interruption=meter=null;
            }
            lastSnapshot=SystemClock.elapsedRealtime();
            long wall=System.currentTimeMillis();
            StringBuilder script=new StringBuilder();
            if(full!=null)full.append(script,lastSnapshot,wall,stop!=null||measurement!=null);
            if(stop!=null)stop.append(script,lastSnapshot,wall,measurement!=null);
            if(measurement!=null)measurement.append(script,lastSnapshot,wall,false);
            page.evaluateJavascript(script.toString(),ignored->acknowledged());
        }
        @Override public void unavailable(){
            ui.post(()->{
                if(presenter!=this||paused)return;
                stopFeed();origin=null;message="콤마 연결이 끊겼습니다.";
                if(scan==null&&prefs.getBoolean("auto",true)&&carrot==null)discover(false,null);
                else update(false,false);
            });
        }
        @Override public void recordingError(){
            ui.post(()->{
                if(presenter!=this)return;
                progress="진단 기록 일부를 저장하지 못했습니다. 저장 공간을 확인하세요.";
                update(false,false);
            });
        }
    }
    private String saved(){return prefs.getBoolean("remember",true)?Address.origin(prefs.getString("origin","")):null;}
    private void update(boolean settings,boolean home){
        if(isDestroyed()||isFinishing()||page==null)return;
        try{
            String host=origin==null?saved():origin;
            JSONObject p=new JSONObject().put("version",AppUpdate.installed(this)).put("ip",host==null?"":Uri.parse(host).getHost()).put("connected",origin!=null)
                .put("connection",message).put("searching",scan!=null).put("openSettings",settings).put("home",home)
                .put("progress",progress).put("busy",sending.get()).put("receipt",prefs.getString("receipt",""))
                .put("received",prefs.getString("received","")).put("history",new JSONArray(prefs.getString("history","[]")));
            for(String key:new String[]{"auto","remember","collect"})p.put(key,prefs.getBoolean(key,true));
            Report.State state=transfer;
            p.put("updateNote",updateNote);
            if(state!=null)p.put("transfer",state.json(startedAt));
            page.evaluateJavascript("(()=>{const p="+p+";window.CarrotTurnLab?.update(p);window.CarrotPhone?.(p)})()",null);
        }catch(JSONException ignored){}
    }
    private void action(String name,String arg){
        if(paused||name==null)return;
        switch(name){
            case "ready":update(false,false);break;
            case "find":discover(false,null,true);break;
            case "carrot":discover(true,null);break;
            case "manual":
                String ip=Address.origin(arg);
                if(ip==null){message="사설 IPv4 주소를 입력하세요. 포트는 7000입니다.";update(false,false);}
                else discover(false,ip);break;
            case "auto":case "remember":case "collect":
                boolean on=!prefs.getBoolean(name,true);
                SharedPreferences.Editor edit=prefs.edit().putBoolean(name,on);
                if(name.equals("remember")){
                    if(!on)edit.remove("origin");else if(origin!=null)edit.putString("origin",origin);
                }
                edit.apply();
                if(name.equals("auto")){
                    if(!on){stopScan();message=origin==null?"자동 검색 꺼짐":"콤마 연결됨";}
                    else if(origin==null)discover(false,null);
                }
                if(name.equals("collect")){startFeed();if(!on)journal.close();}
                update(false,false);break;
            case "models":
                if(models!=null&&models.isShowing())return;
                final int session=epoch;
                final String host=origin;
                models=new ModelDialog(this,host,()->host!=null&&!paused&&session==epoch&&host.equals(origin));
                models.show();break;
            case "appupdate":
                if(updater==null)updater=new AppUpdate(this);
                updater.check();break;
            case "send":sendLogs();break;
            case "export":
                if(!journal.available()){progress="저장된 주행 기록이 없습니다.";update(false,false);break;}
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("application/zip").putExtra(Intent.EXTRA_TITLE,"CARROT-v5-"+System.currentTimeMillis()+".zip"),EXPORT);break;
            case "copy":
                String number=arg!=null&&arg.matches("[0-9]{6}")?arg:prefs.getString("receipt","");
                if(number.matches("[0-9]{6}")){
                    ((ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("접수번호",number));
                    Toast.makeText(this,"접수번호 복사 완료",Toast.LENGTH_SHORT).show();
                }break;
        }
    }
    private void stopScan(){epoch++;ui.removeCallbacks(retry);if(scan!=null)scan.cancel();scan=null;}
    private void discover(boolean web,String manual){
        discover(web,manual,false);
    }
    private void discover(boolean web,String manual,boolean explicit){
        if(paused||choosing)return;
        stopScan();final int request=epoch;
        final LanScanner.Cancellation cancel=new LanScanner.Cancellation();scan=cancel;
        final String previous=manual!=null?manual:origin!=null?origin:saved();
        final boolean sweep=manual==null&&(web||explicit||prefs.getBoolean("auto",true));
        message="같은 네트워크에서 콤마를 찾고 있습니다…";update(false,false);
        new Thread(()->{
            ArrayList<String> choices=new ArrayList<>();
            try{
                List<LanScanner.Route> routes=new ArrayList<>();
                for(AndroidLanRoutes.Entry entry:AndroidLanRoutes.collect(this))routes.add(entry.route);
                ViewProbe probe=new ViewProbe();
                if(previous!=null&&!explicit){
                    LanScanner.Target t=LanScanner.findPreferred(routes,Collections.singletonList(previous),probe,cancel);
                    if(t!=null)choices.add(t.origin());
                }
                if(choices.isEmpty()&&sweep&&!cancel.stopped()){
                    LanScanner.Result found=LanScanner.scan(LanScanner.plan(routes,Collections.emptyList()),probe,cancel,(done,total)->{},20000);
                    for(LanScanner.Target t:found.found)choices.add(t.origin());
                }
            }catch(Exception ignored){}
            ui.post(()->{
                // scan() closes all its sockets on normal completion, including the cancellation token.
                if(request!=epoch||paused||isFinishing())return;
                scan=null;
                if(choices.isEmpty()){
                    if(explicit&&origin!=null&&SystemClock.elapsedRealtime()-lastSnapshot<2000){
                        message="기존 콤마 연결됨 · "+Uri.parse(origin).getHost()+" · 추가 기기 없음";
                        update(false,false);return;
                    }
                    message="콤마를 찾지 못했습니다. 같은 Wi-Fi·핫스팟 또는 IP 주소를 확인하세요.";
                    update(web,false);if(origin==null&&prefs.getBoolean("auto",true))ui.postDelayed(retry,12000);return;
                }
                if(choices.size()==1){connect(choices.get(0),web,manual!=null);return;}
                choosing=true;
                new AlertDialog.Builder(this).setTitle("콤마 선택").setItems(choices.toArray(new String[0]),
                    (d,i)->connect(choices.get(i),web,false)).setNegativeButton("취소",null)
                    .setOnDismissListener(d->choosing=false).show();
            });
        },"comma-discovery").start();
    }
    private void connect(String host,boolean web,boolean home){
        if(paused||Address.origin(host)==null)return;
        stopScan();lastSnapshot=0;AndroidLanRoutes.route(this,host);origin=host;
        if(prefs.getBoolean("remember",true))prefs.edit().putString("origin",host).apply();
        message="연결됨 · "+Uri.parse(host).getHost()+" · 포트 7000";update(false,home);startFeed();
        if(web)openCarrot(host);
    }
    private void openCarrot(String host){
        if(carrot!=null)return;
        panel=new LinearLayout(this);panel.setOrientation(LinearLayout.VERTICAL);panel.setBackgroundColor(NAVY);
        LinearLayout bar=new LinearLayout(this);bar.setGravity(Gravity.CENTER_VERTICAL);bar.setPadding(dp(12),0,dp(12),0);
        Button back=new Button(this);back.setText("‹  뒤로가기");back.setTextColor(Color.WHITE);back.setTextSize(18);
        back.setBackgroundTintList(android.content.res.ColorStateList.valueOf(0xff19364e));
        back.setOnClickListener(v->closeCarrot());bar.addView(back);
        TextView title=new TextView(this);title.setText("CARROT 조향보조   ·   당근웹 설정");title.setTextColor(Color.WHITE);
        title.setGravity(Gravity.CENTER);title.setTextSize(19);bar.addView(title,new LinearLayout.LayoutParams(0,-1,1));
        panel.addView(bar,new LinearLayout.LayoutParams(-1,dp(54)));
        carrot=browser();carrot.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView v,WebResourceRequest r){return !r.getUrl().toString().startsWith(host+"/");}
            @Override public void onReceivedError(WebView v,WebResourceRequest r,WebResourceError e){
                if(r.isForMainFrame())title.setText("연결 실패 · 뒤로가기로 다시 검색하세요");
            }
        });
        panel.addView(carrot,new LinearLayout.LayoutParams(-1,0,1));root.addView(panel,new FrameLayout.LayoutParams(-1,-1));
        carrot.loadUrl(host+"/#/settings");
    }
    private void closeCarrot(){
        if(carrot==null)return;
        carrot.stopLoading();panel.removeView(carrot);root.removeView(panel);carrot.destroy();carrot=null;panel=null;
        if(!paused&&origin==null)ui.post(retry);
    }
    void updateReady(){
        if(isDestroyed()||isFinishing()||page==null)return;
        AppUpdate.Release r=UpdateJob.cached(this);
        boolean auto=UpdateJob.enabled(this);
        updateNote=auto?"자동 업데이트 켜짐":"자동 업데이트 꺼짐";
        if(auto&&!getPackageManager().canRequestPackageInstalls())updateNote="자동 업데이트 · 설치 권한 필요";
        if(r!=null){
            boolean silent=UpdateJob.automatic(this,r);
            updateNote="v"+r.name+(silent?" · 앱 종료 후 설치 예정":" · 설치 준비 완료");
            if(auto&&!silent&&!paused&&notified!=r.code){
                notified=r.code;
                Toast.makeText(this,"새 버전을 받았습니다. 설정 → 앱 업데이트에서 설치를 완료하세요.",Toast.LENGTH_LONG).show();
            }
        }
        if(!paused)update(false,false);
    }
    private final Runnable renderTransfer=()->{if(!paused)update(false,false);};
    private static void renderProgress(){
        MainActivity screen=foreground.get();
        if(screen!=null){
            screen.ui.removeCallbacks(screen.renderTransfer);
            screen.ui.post(screen.renderTransfer);
        }
    }
    private static void transfer(Report.State state){
        transfer=state;progress=state.title;
        renderProgress();
    }
    private void sendLogs(){
        if(!sending.compareAndSet(false,true))return;
        Context app=getApplicationContext();
        startedAt=SystemClock.elapsedRealtime();
        transfer(new Report.State("prepare","기록을 준비하고 있습니다.","",0,0));
        new Thread(()->{
            try{
                String ticket=Report.submit(app,journal,prefs,(body,part)->Report.post(app,body,part),MainActivity::transfer);
                Report.State last=transfer;
                transfer(new Report.State("done","전송 완료","접수번호 "+ticket,last.total,last.total));
            }catch(Exception e){
                String reason=e instanceof IOException&&e.getMessage()!=null&&e.getMessage().matches(".*[가-힣].*")?
                    e.getMessage():"인터넷 연결을 확인하고 다시 시도하세요.";
                Report.State last=transfer;
                boolean keep=new File(app.getFilesDir(),"pending.zip").isFile();
                transfer(new Report.State(keep?"paused":"error",keep?"전송 일시 중지":"전송 준비 실패",reason,last.acked,last.total));
            }finally{sending.set(false);renderProgress();UpdateJob.defer(app);}
        },"carrot-diagnostics").start();
    }
    @Override protected void onActivityResult(int code,int result,Intent data){
        super.onActivityResult(code,result,data);
        if(code!=EXPORT||result!=RESULT_OK||data==null||data.getData()==null)return;
        Uri uri=data.getData();
        new Thread(()->{
            try(OutputStream stream=getContentResolver().openOutputStream(uri)){
                journal.export(stream);progress="PC용 로그 저장 완료";
            }catch(Exception e){progress="로그 저장 실패 · 저장 위치와 공간을 확인하세요.";}
            ui.post(()->update(false,false));
        },"carrot-export").start();
    }
    @Override public void onBackPressed(){
        if(carrot!=null){closeCarrot();return;}
        page.evaluateJavascript("!!window.CarrotTurnLab&&window.CarrotTurnLab.back()",v->{if(!"true".equals(v))finish();});
    }
    @Override protected void onStart(){super.onStart();UpdateJob.start(this);}
    @Override protected void onResume(){
        super.onResume();paused=false;
        foreground=new java.lang.ref.WeakReference<>(this);
        updateReady();
        ModelCloud cloud=new ModelCloud(this);
        if(!cloudChecked&&cloud.hasReader()){
            cloudChecked=true;
            new Thread(()->{
                try{
                    String old=cloud.index().optString("head");
                    JSONObject row=cloud.fetch(this,null);
                    if(!old.equals(row.getString("commit")))ui.post(()->{
                        if(!paused&&!isFinishing())Toast.makeText(this,
                            "새 PC 학습 결과를 받았습니다. 설정에서 학습 결과 관리를 확인하세요.",Toast.LENGTH_LONG).show();
                    });
                }catch(Exception ignored){/* Keep the verified offline copy. */}
            },"v5-check").start();
        }
        if(updater!=null)updater.resume();
        if(!sending.get()&&transfer==null&&new File(getFilesDir(),"pending.zip").isFile())
            transfer(new Report.State("paused","전송 일시 중지","저장된 묶음부터 이어 보낼 수 있습니다.",prefs.getInt("next",0),prefs.getInt("total",0)));
        if(origin!=null){AndroidLanRoutes.route(this,origin);startFeed();}
        else if(prefs.getBoolean("auto",true))discover(false,null);
        else if(saved()!=null)discover(false,saved());
        if(carrot!=null)carrot.onResume();
        page.onResume();page.evaluateJavascript("window.CarrotTurnLab&&window.CarrotTurnLab.resume()",null);
        update(false,false);
    }
    @Override protected void onPause(){
        if(foreground.get()==this)foreground.clear();
        if(models!=null&&models.isShowing())models.dismiss();
        paused=true;stopFeed();stopScan();journal.close();
        if(carrot!=null)carrot.onPause();
        page.evaluateJavascript("window.CarrotTurnLab&&window.CarrotTurnLab.pause()",null);page.onPause();super.onPause();
    }
    @Override protected void onStop(){AndroidLanRoutes.clearBinding(this);UpdateJob.stop(getApplicationContext());super.onStop();}
    @Override protected void onDestroy(){
        if(updater!=null)updater.close();
        stopFeed();stopScan();closeCarrot();root.removeView(page);page.destroy();page=null;
        AndroidLanRoutes.clearBinding(this);super.onDestroy();
    }
}
