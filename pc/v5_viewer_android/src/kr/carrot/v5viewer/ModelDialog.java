package kr.carrot.v5viewer;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.text.InputFilter;
import android.text.InputType;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.function.BooleanSupplier;
import org.json.*;

/** Private GitHub downloads and local history. WebViews never receive the confirmation code. */
final class ModelDialog extends Dialog {
    private static final int BG=0xff08131f,PANEL=0xff102434,LINE=0xff28445c,WHITE=0xffedf6ff,
        BLUE=0xff75ceff,MUTED=0xffafc4d7,GREEN=0xff78e3bc,AMBER=0xffffbb78;
    private final Activity owner;
    private final String host;
    private final BooleanSupplier connected;
    private final Handler main=new Handler(Looper.getMainLooper());
    private final SimpleDateFormat kst=new SimpleDateFormat("yyyy.MM.dd  HH:mm:ss",Locale.KOREA);
    private LinearLayout content;
    private ScrollView scroll;
    private TextView status;
    private Button refresh;
    private String ticket,expected;
    private String currentId,queuedId,latestId;
    private boolean canSchedule;
    private AlertDialog prompt;
    private volatile int generation;
    private final ModelCloud cloud;
    private boolean paired;
    private String selectedSlot="latest",notice="";
    private boolean busy;
    private Runnable timeout;
    private final String protocol="carrot-turnlab-models-v1";

    ModelDialog(Activity a,String origin,BooleanSupplier session){
        super(a,android.R.style.Theme_Material_NoActionBar);
        owner=a;cloud=new ModelCloud(a);host=origin;connected=session;kst.setTimeZone(TimeZone.getTimeZone("Asia/Seoul"));
    }
    private int dp(int n){return Math.round(n*owner.getResources().getDisplayMetrics().density);}
    private GradientDrawable bg(int color,int line){
        GradientDrawable g=new GradientDrawable();g.setCornerRadius(dp(13));g.setColor(color);
        g.setStroke(dp(1),line);return g;
    }
    private TextView label(String value,int size,int color,boolean bold){
        TextView t=new TextView(owner);t.setText(value);t.setTextSize(size);t.setTextColor(color);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);return t;
    }
    private LinearLayout box(int orientation){
        LinearLayout b=new LinearLayout(owner);b.setOrientation(orientation);b.setGravity(Gravity.CENTER_VERTICAL);return b;
    }
    private Button button(String text,boolean primary,View.OnClickListener click){
        Button b=new Button(owner);b.setAllCaps(false);b.setText(text);b.setTextSize(15);
        b.setTextColor(primary?BG:WHITE);b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(bg(primary?BLUE:0xff173248,primary?BLUE:LINE));
        b.setMinHeight(dp(46));b.setMinimumHeight(dp(46));b.setMinWidth(dp(72));
        b.setPadding(dp(16),dp(7),dp(16),dp(7));b.setOnClickListener(click);return b;
    }
    private Button removeButton(String title,View.OnClickListener click){
        Button b=button(title,false,click);
        b.setTextColor(0xffffada7);b.setBackground(bg(0xff34232d,0xff75414a));
        return b;
    }
    private void add(View view){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.bottomMargin=dp(10);
        content.addView(view,lp);
    }
    private void showMessage(String s,int color){status.setTextColor(color);status.setText(s);}
    @Override protected void onCreate(Bundle state){
        super.onCreate(state);
        LinearLayout base=box(LinearLayout.VERTICAL);base.setBackgroundColor(BG);
        base.setPadding(dp(20),dp(10),dp(20),dp(6));
        base.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(dp(20)+i.getSystemWindowInsetLeft(),dp(10)+i.getSystemWindowInsetTop(),
                dp(20)+i.getSystemWindowInsetRight(),dp(6)+i.getSystemWindowInsetBottom());return i;
        });
        LinearLayout top=box(LinearLayout.HORIZONTAL);
        top.addView(label("학습 결과 관리",22,WHITE,true),new LinearLayout.LayoutParams(0,-2,1));
        top.addView(button("GitHub 버전",false,v->versions()));
        top.addView(new Space(owner),dp(9),1);
        refresh=button("새로고침",false,v->load());top.addView(refresh);
        Space space=new Space(owner);top.addView(space,dp(10),1);
        top.addView(button("닫기",false,v->dismiss()));base.addView(top,-1,-2);
        status=label("",14,MUTED,false);status.setPadding(0,dp(8),0,dp(10));status.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        base.addView(status,-1,-2);
        scroll=new ScrollView(owner);content=box(LinearLayout.VERTICAL);
        scroll.addView(content,-1,-2);base.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        setContentView(base);getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
    }
    @Override protected void onStart(){super.onStart();load();}
    @Override public void dismiss(){
        if(prompt!=null){prompt.dismiss();prompt=null;}
        generation++;cancelTicket();super.dismiss();
    }
    private void cancelTicket(){
        if(timeout!=null)main.removeCallbacks(timeout);
        final String id=ticket;ticket=null;
        if(id!=null)new Thread(()->{try{post(new JSONObject().put("action","cancel").put("ticket",id));}catch(Exception ignored){}},"v5-cancel").start();
    }
    private void load(){
        if(busy)return;
        cancelTicket();start("list",null,null,null);
    }
    private JSONObject post(JSONObject data)throws Exception{
        if(host==null||!host.equals(Address.origin(host)))throw new IOException();
        HttpURLConnection c=(HttpURLConnection)new URL(host+"/api/turnlab/models").openConnection(Proxy.NO_PROXY);
        try{
            c.setRequestMethod("POST");c.setConnectTimeout(2400);c.setReadTimeout(13000);
            c.setInstanceFollowRedirects(false);c.setUseCaches(false);c.setDoOutput(true);
            c.setRequestProperty("Origin",host);c.setRequestProperty("Content-Type","application/json");
            byte[] body=Report.bytes(data.toString());c.setFixedLengthStreamingMode(body.length);
            try(OutputStream out=c.getOutputStream()){out.write(body);}
            int rc=c.getResponseCode();
            if(rc==403)return new JSONObject().put("error","forbidden");
            if(rc==429)return new JSONObject().put("error","busy");
            if(rc==404||rc==405||rc==422)return new JSONObject().put("error","upgrade");
            if(rc!=200)throw new IOException();
            JSONObject result=new JSONObject(new String(Report.read(c.getInputStream(),262144),StandardCharsets.UTF_8));
            if(!protocol.equals(result.optString("protocol")))throw new IOException();
            return result;
        }finally{c.disconnect();}
    }
    private void start(String action,String revision,JSONObject choice,String code){
        if(busy)return;
        boolean reading=action.equals("list"),reboot=action.equals("reboot");
        boolean deleting=action.equals("prepare_delete")||action.equals("delete_confirm");
        boolean signedDelete=action.equals("prepare_delete")&&paired;
        boolean submitCode=action.equals("confirm")||action.equals("bindconfirm")||action.equals("delete_confirm");
        if(!reading&&!connected.getAsBoolean()){fail("연결이 바뀌었습니다. 다시 열어 주세요.");return;}
        int round=++generation;
        busy=true;refresh.setEnabled(false);content.removeAllViews();scroll.scrollTo(0,0);
        showMessage(reboot?"콤마의 시동과 주행보조 상태를 확인하고 있습니다…":reading?"학습 결과 확인 중…":action.startsWith("bind")?
            "휴대폰 등록 확인 중…":deleting?"삭제할 모델을 확인하고 있습니다…":"선택한 모델을 확인하고 있습니다…",BLUE);
        final String id=ticket;
        if(submitCode){ticket=null;main.removeCallbacks(timeout);}
        new Thread(()->{
            try{
                JSONObject query=new JSONObject().put("action",action);
                if(action.equals("prepare")||action.equals("authorize"))query.put("revision",revision).put("target",choice.getString("id")).put("on_reboot",true);
                if(reboot)query.put("ticket",code);
                if(submitCode)query.put("ticket",id).put("code",code);
                if(action.equals("prepare_delete"))query.put("revision",revision).put("target",digest(choice,"id"))
                    .put("key",signedDelete?cloud.id():"");
                if(action.equals("bind"))query.put("key",cloud.key());
                if(action.equals("authorize"))query.put("key",cloud.id());
                JSONObject result;
                if(reading&&!connected.getAsBoolean())result=new JSONObject().put("offline",true);
                else{
                    try{
                        if((reboot||deleting)&&(!connected.getAsBoolean()||round!=generation))throw new IOException();
                        result=post(query);
                        if(reading&&"busy".equals(result.optString("error"))){
                            Thread.sleep(500);
                            if(round!=generation)return;
                            if(!connected.getAsBoolean())throw new IOException();
                            result=post(query);
                        }
                    }
                    catch(IOException e){if(!reading)throw e;result=new JSONObject().put("offline",true);}
                }
                if(!result.has("error")&&action.equals("authorize")){
                    JSONObject request=cloud.signed(result.getString("ticket"),revision,choice);
                    if(!connected.getAsBoolean()||round!=generation)throw new IOException();
                    result=post(request);
                }
                if(action.equals("prepare_delete")&&!result.has("error")){
                    String target=digest(choice,"id");
                    if(!"delete".equals(result.getString("operation"))||!revision.equals(digest(result,"revision"))||
                        !target.equals(digest(result,"target")))throw new SecurityException();
                    if(signedDelete){
                        JSONObject request=cloud.signedRemoval(result.getString("ticket"),revision,target);
                        if(!connected.getAsBoolean()||round!=generation)throw new IOException();
                        result=post(request);
                    }
                }
                if(action.equals("bind")&&!result.has("error")&&!cloud.id().equals(result.getString("fingerprint")))throw new SecurityException();
                if(action.equals("bindconfirm")&&!result.has("error"))cloud.register(result);
                boolean mine=cloud.paired(result.optString("binding"));
                JSONObject saved=null,selection=null;
                if(cloud.hasReader()&&!result.has("error")&&(reading||result.has("models"))){
                    try{saved=cloud.cached(selectedSlot);}catch(Exception ignored){}
                    if("selection".equals(selectedSlot))selection=saved;
                    else try{selection=cloud.cached("selection");}catch(Exception ignored){}
                }
                final JSONObject reply=result,cache=saved,previous=selection;
                main.post(()->{
                    if(round!=generation||!isShowing()){
                        if(reply.has("ticket")){ticket=reply.optString("ticket");cancelTicket();}
                        return;
                    }
                    busy=false;refresh.setEnabled(true);
                    if(!reading&&!connected.getAsBoolean()){fail("콤마 연결이 바뀌었습니다. 다시 연결해 현재 버전을 확인하세요.");return;}
                    try{
                        if(reboot){
                            if(reply.optBoolean("reboot_requested"))
                                showMessage("콤마에 재부팅을 요청했습니다. 다시 연결한 뒤 현재 모델을 확인하세요.",GREEN);
                            else{
                                String reason=reply.optString("error");
                                notice="offroad".equals(reason)?"변경 예약을 유지합니다. 시동과 주행보조를 끈 뒤 재부팅하세요.":
                                    "expired".equals(reason)?"재부팅 확인 시간이 지났습니다. 예약된 모델을 다시 선택하세요.":error(reason);
                                load();
                            }
                        }
                        else if(reply.has("error")&&action.startsWith("bind"))fail(pairError(reply.optString("error")));
                        else if(reply.has("error"))fail(error(reply.optString("error")));
                        else if(action.equals("bind"))confirm(reply,null,false);
                        else if(action.equals("bindconfirm")){selectedSlot="latest";download(null);}
                        else if(action.equals("prepare"))confirm(reply,choice,false);
                        else if(action.equals("prepare_delete")&&!signedDelete)confirm(reply,choice,true);
                        else if(reply.optBoolean("offline")&&reading)offline(cache,previous);
                        else{
                            if(deleting)verifyRemoval(reply,digest(choice,"id"));
                            paired=mine;list(reply,action.equals("confirm")||action.equals("authorize"),cache,previous);
                        }
                    }catch(Exception invalid){fail("콤마의 응답을 확인할 수 없습니다. 새로고침해 주세요.");}
                });
            }catch(Exception e){
                main.post(()->{if(round==generation&&isShowing())fail(reboot?
                    "재부팅 응답을 받지 못했습니다. 다시 연결한 뒤 현재 모델과 예약을 확인하세요.":
                    deleting?"삭제 결과를 확인할 수 없습니다. 새로고침해 보관 목록을 확인하세요.":
                    "응답을 확인할 수 없습니다. 새로고침해 현재 버전을 확인하세요.");});
            }
        },"v5-models").start();
    }
    private void download(String tag){
        if(busy||ticket!=null)return;
        if(!cloud.hasReader()){
            if(paired&&connected.getAsBoolean())bind();
            else showMessage("콤마와 같은 Wi-Fi에 연결하고 휴대폰 등록 상태를 확인하세요.",AMBER);
            return;
        }
        busy=true;refresh.setEnabled(false);
        int round=++generation;
        showMessage("GitHub에서 학습 결과를 확인하고 있습니다…",BLUE);
        new Thread(()->{
            boolean ok=false,cached=false;
            try{cloud.fetch(owner,tag);ok=true;}catch(Exception ignored){
                try{
                    JSONObject saved=cloud.cached(tag==null?"latest":"selection");
                    cached=tag==null||tag.equals(saved.getLong("ms")+"-"+saved.getString("id"));
                }catch(Exception absent){}
            }
            final boolean success=ok,available=cached;
            main.post(()->{
                if(round!=generation||!isShowing())return;
                busy=false;refresh.setEnabled(true);
                if(success||available)selectedSlot=tag==null?"latest":"selection";
                notice=success?"GitHub 다운로드 및 서명 확인 완료":available?
                    "오프라인 · 휴대폰에 저장된 버전입니다.":"선택한 버전을 받지 못했습니다. 기존 목록을 유지합니다.";
                load();
            });
        },"v5-github").start();
    }
    private void versions(){
        if(busy||ticket!=null)return;
        JSONArray refs=cloud.index().optJSONArray("refs");
        if(refs==null||refs.length()==0){download(null);return;}
        String[] names=new String[refs.length()+1];names[0]="최신 결과 확인 및 다운로드";
        try{
            for(int i=0;i<refs.length();i++){
                JSONObject ref=refs.getJSONObject(i);
                String t=ref.getString("tag");
                names[i+1]=kst.format(new Date(Long.parseLong(t.substring(0,13))))+"   ·   "+t.substring(14,22)
                    +"   ·   커밋 "+ref.getString("commit").substring(0,8);
            }
            new AlertDialog.Builder(owner).setTitle("GitHub 학습 결과").setItems(names,(d,i)->
                download(i==0?null:refs.optJSONObject(i-1).optString("tag"))).setNegativeButton("취소",null).show();
        }catch(Exception e){download(null);}
    }
    private void offline(JSONObject cache,JSONObject previous)throws JSONException{
        paired=false;
        showMessage("콤마 연결 전  ·  인터넷으로 미리 받을 수 있습니다.",BLUE);
        if(!notice.isEmpty()){add(label(notice,14,MUTED,false));notice="";}
        if(cache!=null)pcResult(cache,null,new HashSet<>());
        else add(label(cloud.hasReader()?"GitHub 버전에서 학습 결과를 다운로드하세요.":"연결 후 휴대폰 등록 상태를 확인합니다.",16,WHITE,true));
        if(previous!=null&&previous!=cache)phoneCopy(previous);
        add(label("적용할 때는 콤마와 같은 Wi-Fi로 연결한 뒤 학습 결과 관리를 다시 여세요.",14,MUTED,false));
    }
    private void bind(){
        if(busy||ticket!=null)return;
        new AlertDialog.Builder(owner).setTitle(paired?"GitHub 다운로드 설정 복구":"이 휴대폰 등록").setMessage(
            "P단에 완전히 정차하고 주행보조를 끄세요. 시동을 끈 상태에서도 등록할 수 있습니다.\n"+
            (paired?"콤마의 확인 번호로 이 휴대폰의 다운로드 설정을 다시 받습니다.":"기존에 등록한 휴대폰이 있으면 교체됩니다."))
            .setPositiveButton("등록 시작",(d,i)->start("bind",null,null,null)).setNegativeButton("취소",null).show();
    }
    private void choose(String rev,JSONObject row){
        if(busy||ticket!=null)return;
        if(!canSchedule){showMessage(error("upgrade"),AMBER);return;}
        expected=row.optString("id");
        if(!paired){start("prepare",rev,row,null);return;}
        if(expected.equals(queuedId)){start("authorize",rev,row,null);return;}
        boolean cancel=expected.equals(currentId);
        String when=kst.format(new Date(row.optLong("ms")));
        prompt=new AlertDialog.Builder(owner).setTitle(cancel?"변경 예약을 취소할까요?":"이 모델로 변경할까요?")
            .setMessage(when+"  ·  "+expected.substring(0,8)+(cancel?"\n재부팅 후에도 현재 모델을 유지합니다.":
                "\n콤마를 재부팅하면 이 모델이 적용됩니다. 기존 모델과 속도 설정은 보존됩니다. PC 평가값은 실차 성능과 다를 수 있습니다."))
            .setPositiveButton(cancel?"예약 취소 확인":"적용 확인",(d,i)->start("authorize",rev,row,null)).setNegativeButton("닫기",null).show();
    }
    private void askRemove(JSONObject row,String revision){
        if(busy||ticket!=null||!isShowing())return;
        final boolean phone=revision==null;
        final String id=row.optString("id"),commit=row.optString("commit");
        if(!id.matches("[0-9a-f]{64}"))return;
        String what=kst.format(new Date(row.optLong("ms")))+"  ·  모델 "+id.substring(0,8);
        String message=phone?"휴대폰에 내려받은 선택 버전만 지웁니다. 콤마와 PC의 모델은 그대로 유지되며 GitHub에서 다시 받을 수 있습니다.":
            "콤마에서 이 모델과 학습 상세 정보를 지웁니다. 삭제한 버전으로 롤백하려면 다시 등록해야 합니다.\n휴대폰, PC와 GitHub의 사본은 유지됩니다.";
        int round=generation;
        prompt=new AlertDialog.Builder(owner).setTitle(phone?"휴대폰 사본을 삭제할까요?":"콤마에서 이 모델을 삭제할까요?")
            .setMessage(what+"\n\n"+message)
            .setNegativeButton("취소",null)
            .setPositiveButton(phone?"휴대폰에서 삭제":paired?"콤마에서 삭제":"확인 번호 요청",(d,i)->{
                if(round!=generation||!isShowing()||busy||ticket!=null)return;
                if(phone)removePhoneCopy(id,commit);
                else start("prepare_delete",revision,row,null);
            }).show();
        prompt.getButton(AlertDialog.BUTTON_POSITIVE).setTextColor(0xffffada7);
    }
    private void removePhoneCopy(String id,String commit){
        int round=++generation;
        busy=true;refresh.setEnabled(false);content.removeAllViews();
        showMessage("휴대폰에 저장된 버전을 확인하고 있습니다…",BLUE);
        new Thread(()->{
            boolean removed=false;
            try{cloud.clearSelection(id,commit);removed=true;}catch(Exception ignored){}
            final boolean done=removed;
            main.post(()->{
                if(round!=generation||!isShowing())return;
                busy=false;refresh.setEnabled(true);
                if(done)selectedSlot="latest";
                notice=done?"휴대폰에서 모델 "+id.substring(0,8)+" 사본을 삭제했습니다.":"저장된 버전이 바뀌었거나 삭제 결과를 확인할 수 없습니다.";
                load();
            });
        },"v5-remove-selection").start();
    }
    private void verifyRemoval(JSONObject result,String target)throws JSONException{
        String queued=result.isNull("queued")?null:digest(result,"queued");
        if(!target.equals(digest(result,"deleted"))||!currentId.equals(digest(result,"current"))||
            !latestId.equals(digest(result,"latest"))||!result.has("queued")||!Objects.equals(queuedId,queued))
            throw new JSONException("changed selection");
        JSONArray models=result.getJSONArray("models");
        for(int i=0;i<models.length();i++)if(target.equals(digest(models.getJSONObject(i),"id")))throw new JSONException("still listed");
        notice="콤마에서 모델 "+target.substring(0,8)+"을 삭제했습니다.";
    }
    private void askReboot(String token,String model)throws JSONException{
        if(!token.matches("[0-9a-f]{32}"))throw new JSONException("reboot ticket");
        prompt=new AlertDialog.Builder(owner).setTitle("재부팅하시겠습니까?")
            .setMessage("콤마를 재부팅하면 모델 "+model.substring(0,8)+"이 적용됩니다.\n시동과 주행보조가 꺼져 있을 때만 재부팅할 수 있습니다.\n‘나중에’를 선택해도 다음 재부팅 때 적용됩니다.")
            .setNegativeButton("나중에",null)
            .setPositiveButton("지금 재부팅",(d,i)->{if(isShowing())start("reboot",null,null,token);}).show();
    }
    private void fail(String message){
        busy=false;refresh.setEnabled(true);content.removeAllViews();showMessage(message,AMBER);
    }
    private String pairError(String type){
        switch(type){
            case "park_required":return "P단에 완전히 정차하고 주행보조를 끈 뒤 휴대폰 등록을 다시 시작하세요.";
            case "signals":return "콤마가 주차 상태를 확인하지 못했습니다. 차량 신호가 안정되면 다시 시도하세요.";
            case "expired":return "등록이 취소됐거나 시간이 지났습니다. 주차 상태에서 휴대폰 등록을 다시 시작하세요.";
            case "wrong_code":return "번호가 일치하지 않습니다. 휴대폰 등록을 다시 시작하세요.";
            default:return error(type);
        }
    }
    private String error(String type){
        switch(type){
            case "no_cloud":return "콤마에 PC 전송 설정을 먼저 등록하세요.";
            case "pair_required":return "이 콤마에 등록된 휴대폰으로 승인하거나 다시 등록하세요.";
            case "upgrade":return "변경 예약을 사용하려면 콤마의 carrot-wip-hybrid를 업데이트하고 재부팅하세요.";
            case "offroad":return "시동과 주행보조를 끈 뒤 잠시 기다렸다가 새로고침하세요.";
            case "busy":return "저장 작업이 끝나면 새로고침하세요. 계속되면 콤마의 carrot-wip-hybrid를 업데이트하세요.";
            case "signals":return "콤마가 시동 상태를 확인하지 못했습니다. 연결 상태를 확인하고 다시 시도하세요.";
            case "approval":return "새 모델의 조향용 등록이 끝나지 않았습니다. 콤마에서 등록을 완료하세요.";
            case "forbidden":return "같은 사설망에서 일반 모드로 실행 중인 콤마에 연결하세요.";
            case "missing":return "콤마에 등록된 학습 결과가 없습니다.";
            case "pending":return "이미 요청한 확인 번호가 있습니다. 최대 60초 뒤 다시 시도하세요.";
            case "expired":return "확인 시간이 지났습니다. 목록을 새로고침한 뒤 다시 선택하세요.";
            case "wrong_code":return "번호가 일치하지 않습니다. 새로고침하고 모델을 다시 선택하세요.";
            case "protected":return "현재 선택한 모델, 최신 모델, 재부팅 대기 모델은 삭제할 수 없습니다.";
            case "outdated":return "등록 정보가 변경됐습니다. 새로고침해 다시 선택하세요.";
            default:return "모델 파일이나 등록 정보를 확인할 수 없습니다. 새로고침해 현재 버전을 확인하세요.";
        }
    }
    private static String digest(JSONObject data,String name)throws JSONException{
        String value=data.getString(name);
        if(!value.matches("[a-f0-9]{64}"))throw new JSONException("id");return value;
    }
    private String date(JSONObject data)throws JSONException{return kst.format(new Date(data.getLong("ms")));}
    private static String change(double before,double after){
        if(before==after)return "변화 없음";
        String direction=after<before?"감소":"증가";
        if(before==0)return direction;
        return String.format(Locale.KOREA,"%.2f%% %s",100*Math.abs(after-before)/before,direction);
    }
    private void metric(LinearLayout view,String title,double before,double after,String unit){
        if(!Double.isFinite(before)||!Double.isFinite(after)||before<0||after<0)return;
        String value=String.format(Locale.KOREA,"%s   %.3f → %.3f %s   ·   %s",title,before,after,unit,change(before,after));
        view.addView(label(value,14,after<before?GREEN:after>before?AMBER:MUTED,false));
    }
    private void description(LinearLayout left,JSONObject info,String sha,boolean more){
        if(info==null){left.addView(label("저장된 학습 보고서 없음",13,MUTED,false));return;}
        int courses=info.optInt("courses");
        String detail=courses>0?String.format(Locale.KOREA,"%,d코스 균형 학습",courses):"v5 경로 학습";
        detail+="  ·  주행 "+info.optInt("drives")+"회  ·  회전 "+info.optInt("turns")+"건";
        left.addView(label(detail,14,WHITE,false));
        JSONObject comp=info.optJSONObject("comparison"),extra=info.optJSONObject("training");
        if(comp!=null)metric(left,"3초 위치 오차",comp.optDouble("before"),comp.optDouble("after"),"m");
        if(!more)return;
        LinearLayout body=box(LinearLayout.VERTICAL);
        body.setPadding(0,dp(5),0,dp(3));
        body.addView(label("PC 학습  "+kst.format(new Date(info.optLong("ms")))+"  ·  동시 기록 "+info.optInt("paired")+"시점",13,MUTED,false));
        if(extra!=null){
            if(extra.has("frames"))body.addView(label(String.format(Locale.KOREA,"학습 %,d코스  ·  %,d프레임  /  별도 평가 %,d코스",
                courses,extra.optInt("frames"),extra.optInt("holdout")),14,WHITE,false));
            if(extra.has("original"))body.addView(label(String.format(Locale.KOREA,"원본 도로 %,d개",extra.optInt("original")),13,MUTED,false));
            if(extra.has("left"))body.addView(label("실측 회전  ·  좌 "+extra.optInt("left")+"건  /  우 "+extra.optInt("right")+"건",13,MUTED,false));
            if(extra.has("views"))body.addView(label(String.format(Locale.KOREA,"학습 장면 %,d개  ·  학습 반복 %,d회",extra.optInt("views"),extra.optInt("epochs")),13,MUTED,false));
        }
        if(comp!=null){
            String prev=comp.optString("previous");
            body.addView(label("PC 기록 비교  ·  기준 모델 "+prev.substring(0,Math.min(8,prev.length())),14,BLUE,true));
            if(extra!=null){
                String[] keys={"lateral3","wheel1","virtual3"};
                String[] names={"3초 횡방향 오차","1초 핸들각 오차","가상 평가 3초 위치 오차"};
                for(int i=0;i<keys.length;i++){
                    JSONArray pair=extra.optJSONArray(keys[i]);
                    if(pair!=null)metric(body,names[i],pair.optDouble(0),pair.optDouble(1),i==1?"°":"m");
                }
            }
            body.addView(label("PC 예측 비교값입니다. 실제 차량의 조향 성능과 다를 수 있습니다.",12,MUTED,false));
        }else body.addView(label("비교 가능한 이전 평가값 없음",13,MUTED,false));
        if(info.optInt("bytes")>0)body.addView(label(String.format(Locale.KOREA,"모델 파일 %,d바이트",info.optInt("bytes")),13,MUTED,false));
        body.setVisibility(View.GONE);
        TextView expand=label("학습 상세 보기  ▾",14,BLUE,true);
        expand.setPadding(0,dp(7),dp(10),dp(6));expand.setMinHeight(dp(36));
        expand.setOnClickListener(v->{
            boolean open=body.getVisibility()!=View.VISIBLE;
            body.setVisibility(open?View.VISIBLE:View.GONE);
            expand.setText(open?"학습 상세 접기  ▴":"학습 상세 보기  ▾");
        });
        left.addView(expand);left.addView(body);
    }
    private String meta(String sha,JSONObject info,int size){
        String commit=info==null?"":info.optString("commit");
        if(commit.isEmpty())commit=cloud.commit(sha);
        String id="모델 "+sha.substring(0,8);
        if(commit.matches("[0-9a-f]{40}"))id+="  ·  커밋 "+commit.substring(0,8);
        if(size>0)id+=String.format(Locale.KOREA,"  ·  %,.1f KiB",size/1024.0);
        return id;
    }
    private void phoneCopy(JSONObject row)throws JSONException{
        String sha=digest(row,"id");
        LinearLayout card=box(LinearLayout.HORIZONTAL);card.setBackground(bg(PANEL,LINE));
        card.setPadding(dp(16),dp(10),dp(13),dp(10));
        LinearLayout left=box(LinearLayout.VERTICAL);
        left.addView(label("휴대폰에 저장한 선택 버전",15,BLUE,true));
        left.addView(label(date(row)+"  ·  "+meta(sha,row,row.optInt("bytes")),14,WHITE,false));
        card.addView(left,new LinearLayout.LayoutParams(0,-2,1));
        card.addView(removeButton("휴대폰에서 삭제",v->askRemove(row,null)));
        add(card);
    }
    private LinearLayout actions(){
        LinearLayout group=box(LinearLayout.VERTICAL);
        // All children, including gaps, match the width of the widest action.
        // A fixed-width gap would collapse the other children during measurement.
        group.setGravity(Gravity.END|Gravity.CENTER_VERTICAL);
        group.setPadding(dp(8),0,0,0);
        return group;
    }
    private void pcResult(JSONObject pc,String rev,Set<String> registered)throws JSONException{
        String sha=digest(pc,"id");
        if(registered.contains(sha)||pc.getInt("format")!=5)throw new JSONException("pc model");
        LinearLayout card=box(LinearLayout.HORIZONTAL);card.setBackground(bg(0xff102c43,0xff3484b7));
        card.setPadding(dp(16),dp(10),dp(13),dp(6));
        LinearLayout left=box(LinearLayout.VERTICAL);
        String title=pc.has("cache")?("selection".equals(pc.optString("cache"))?"GitHub 선택 버전":"GitHub 최신 버전"):"새 PC 학습 결과";
        left.addView(label(title,16,BLUE,true));
        left.addView(label(date(pc)+"  ·  "+meta(sha,pc,pc.optInt("bytes")),14,WHITE,true));
        description(left,pc,sha,true);
        card.addView(left,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout group=actions();
        if(rev==null)group.addView(label("다운로드 완료",15,GREEN,true));
        else if(!canSchedule)group.addView(label("콤마 업데이트 필요",14,AMBER,true));
        else if(pc.has("cache")&&!paired)group.addView(label("휴대폰 등록 필요",14,AMBER,true));
        else group.addView(button("콤마에 적용",true,v->choose(rev,pc)));
        if("selection".equals(pc.optString("cache"))){
            group.addView(new Space(owner),LinearLayout.LayoutParams.MATCH_PARENT,dp(8));
            group.addView(removeButton("휴대폰에서 삭제",v->askRemove(pc,null)));
        }
        card.addView(group);
        add(card);
    }
    private void list(JSONObject data,boolean applied,JSONObject cache,JSONObject previous)throws JSONException{
        String rev=digest(data,"revision"),current=digest(data,"current"),latest=digest(data,"latest");
        canSchedule=data.has("queued");
        currentId=current;latestId=latest;
        queuedId=data.isNull("queued")?null:digest(data,"queued");
        if(applied&&(!canSchedule||!(queuedId==null?current:queuedId).equals(expected)))throw new JSONException("mismatch");
        boolean assisted=data.getBoolean("assisted");
        JSONArray records=data.getJSONArray("models");
        if(records.length()<1||records.length()>1024||!latest.equals(digest(records.getJSONObject(0),"id")))throw new JSONException("count");
        HashSet<String> ids=new HashSet<>();
        JSONObject active=null;
        for(int i=0;i<records.length();i++){
            JSONObject row=records.getJSONObject(i);String sha=digest(row,"id");
            if(!ids.add(sha))throw new JSONException("duplicate");
            if(sha.equals(current))active=row;
        }
        if(active==null||(queuedId!=null&&(!ids.contains(queuedId)||current.equals(queuedId))))throw new JSONException("selection");
        String next=queuedId!=null?"    →    재부팅 후  "+queuedId.substring(0,8):applied?"  ·  변경 예약 취소 완료":"";
        showMessage("현재  "+date(active)+"  ·  "+current.substring(0,8)+"  |  "+
            (assisted?"조향보조":"관찰 전용")+next,queuedId!=null||applied?GREEN:BLUE);
        if(!canSchedule)add(label(error("upgrade"),14,AMBER,true));
        if(!data.isNull("failed"))add(label("예약한 모델을 확인할 수 없어 기존 모델을 유지했습니다. 다른 모델을 선택하세요.",14,AMBER,true));
        if(!notice.isEmpty()){add(label(notice,14,MUTED,false));notice="";}
        if(paired&&data.optBoolean("cloud")&&!cloud.hasReader()){
            add(label("등록된 휴대폰입니다. 다운로드 설정은 ‘GitHub 버전’에서 복구할 수 있습니다.",14,MUTED,false));
        }else if(data.optBoolean("cloud")&&data.has("binding")&&!paired){
            if(data.isNull("binding"))add(button("휴대폰 등록  ·  최초 1회 인증",true,v->bind()));
            else{
                digest(data,"binding");
                add(label("다른 휴대폰이 등록되어 있습니다.",14,AMBER,true));
                add(button("이 휴대폰으로 교체",false,v->bind()));
            }
        }
        boolean showCache=cache!=null&&!ids.contains(cache.optString("id"))&&paired;
        if(showCache)pcResult(cache,rev,ids);
        if(previous!=null&&(!showCache||cache!=previous))phoneCopy(previous);
        if(!data.has("pc"))add(label("PC 결과를 받으려면 콤마의 carrot-wip-hybrid를 업데이트하세요.",14,AMBER,false));
        else if(data.optBoolean("pc_error"))add(label("PC 결과의 파일을 확인할 수 없습니다. PC에서 다시 전송해 주세요.",14,AMBER,false));
        else if(!data.isNull("pc")&&(cache==null||!paired||!data.getJSONObject("pc").optString("id").equals(cache.optString("id"))))
            pcResult(data.getJSONObject("pc"),rev,ids);
        else if(data.isNull("pc")&&cache==null&&!data.optBoolean("cloud"))add(label("새 PC 결과가 도착하면 새로고침하세요.",14,MUTED,false));
        boolean removable=data.optBoolean("delete_history")&&canSchedule;
        boolean ownerPhone=paired||data.isNull("binding");
        String protection=removable&&records.length()>1?"    |    현재 선택 · 최신 · 재부팅 대기 모델은 삭제할 수 없습니다.":"";
        add(label("콤마에 보관된 버전  ·  "+records.length()+"개"+protection,14,MUTED,true));
        if(!removable&&canSchedule)add(label("이전 모델 삭제는 콤마를 업데이트하고 재부팅한 뒤 사용할 수 있습니다.",14,AMBER,false));
        for(int i=0;i<records.length();i++){
            JSONObject row=records.getJSONObject(i);String sha=digest(row,"id");
            boolean selected=current.equals(sha),newest=latest.equals(sha);
            LinearLayout card=box(LinearLayout.HORIZONTAL);card.setBackground(bg(selected?0xff102f3a:PANEL,selected?0xff327d82:LINE));
            card.setPadding(dp(16),dp(11),dp(13),dp(11));
            LinearLayout left=box(LinearLayout.VERTICAL);
            left.addView(label(date(row),18,WHITE,true));
            JSONObject info=row.optJSONObject("details");
            if(info==null&&cache!=null&&sha.equals(cache.optString("id")))info=cache;
            String meta=(newest?"최신  ·  ":"")+(row.getBoolean("legacy")?"기존 파일  ·  ":"")+meta(sha,info,row.optInt("bytes"));
            left.addView(label(meta,14,newest?BLUE:MUTED,false));
            description(left,info,sha,true);
            card.addView(left,new LinearLayout.LayoutParams(0,-2,1));
            LinearLayout group=actions();
            if(!row.getBoolean("available"))group.addView(label("파일 확인 필요",14,AMBER,true));
            else if(selected){
                group.addView(label("현재 선택",16,GREEN,true));
                if(queuedId!=null&&ownerPhone)group.addView(button("예약 취소",false,v->choose(rev,row)));
            }
            else if(assisted&&!row.getBoolean("approved"))group.addView(label("관찰 전용",14,MUTED,true));
            else if(!canSchedule)group.addView(label("콤마 업데이트 필요",14,AMBER,true));
            else if(!ownerPhone)group.addView(label("휴대폰 등록 필요",14,MUTED,true));
            else if(sha.equals(queuedId))group.addView(button("재부팅 대기",true,v->choose(rev,row)));
            else group.addView(button(newest?"최신 버전으로 복귀":"이 버전으로 롤백",newest,v->choose(rev,row)));
            if(removable&&ownerPhone&&!selected&&!newest&&!sha.equals(queuedId)){
                group.addView(new Space(owner),LinearLayout.LayoutParams.MATCH_PARENT,dp(8));
                Button remove=removeButton("삭제",v->askRemove(row,rev));
                remove.setContentDescription("콤마 모델 "+sha.substring(0,8)+" 삭제");
                group.addView(remove);
            }
            card.addView(group);
            add(card);
        }
        add(label(queuedId!=null?"‘재부팅 대기’를 누르면 재부팅을 다시 요청할 수 있습니다.":"날짜는 한국 시각 기준입니다. 모델을 삭제해도 속도 설정은 유지됩니다.",13,MUTED,false));
        if(applied&&queuedId!=null)askReboot(data.getString("reboot_ticket"),queuedId);
    }
    private void confirm(JSONObject reply,JSONObject choice,boolean deleting)throws JSONException{
        ticket=reply.getString("ticket");
        if(!ticket.matches("[0-9a-f]{32}"))throw new JSONException("ticket");
        boolean binding=choice==null;
        if(binding)showMessage("휴대폰 식별자  "+reply.getString("fingerprint").substring(0,8)+"  ·  콤마의 식별자와 대조하세요.",BLUE);
        else if(deleting)showMessage("삭제할 모델   "+date(choice)+"   ·   "+digest(choice,"id").substring(0,8),AMBER);
        else showMessage("선택한 모델   "+date(choice)+"   ·   "+expected.substring(0,8),BLUE);
        if(!binding&&!deleting&&choice.has("format")){
            add(label("새 PC 결과를 검토한 뒤 승인하세요. PC 비교는 실차 검증을 대신하지 않습니다.",15,AMBER,true));
            add(label("기존 모델은 자동 보관됩니다. 현재 조향보조 설정을 유지하며 폐쇄코스용으로 사용합니다.",14,MUTED,false));
        }
        String where="park".equals(reply.optString("display"))?"P단 유지 · 콤마 주행 화면에서 번호를 확인하세요":
            "offroad".equals(reply.optString("display"))?"시동을 끈 채 콤마 화면에서 번호를 확인하세요":"기존 콤마에서는 시동을 끄고 번호를 확인하세요";
        add(label(binding?where:deleting?"콤마의 ‘보관 모델 삭제’ 번호를 확인하세요":"콤마 화면에서 날짜와 번호를 확인하세요",19,WHITE,true));
        add(label(binding?"식별자가 같을 때만 60초 안에 6자리를 입력하세요. 주차 상태가 바뀌면 다시 등록하세요.":
            deleting?"시동을 끈 상태에서 날짜와 모델이 일치할 때만 60초 안에 확인 번호 6자리를 입력하세요.":
            (expected.equals(currentId)?"변경 예약을 취소합니다.":"재부팅 후 적용됩니다.")+" 시동을 끈 상태에서 60초 안에 확인 번호 6자리를 입력하세요.",14,MUTED,false));
        LinearLayout line=box(LinearLayout.HORIZONTAL);
        EditText input=new EditText(owner);input.setHint("확인 번호");input.setHintTextColor(MUTED);
        input.setTextColor(WHITE);input.setTextSize(22);input.setGravity(Gravity.CENTER);
        input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(6)});
        input.setInputType(InputType.TYPE_CLASS_NUMBER);input.setSingleLine(true);
        input.setSaveEnabled(false);input.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        line.addView(input,new LinearLayout.LayoutParams(0,-2,1));
        line.addView(button("취소",false,v->load()));line.addView(new Space(owner),dp(10),1);
        View.OnClickListener submit=v->{
            String code=input.getText().toString();
            if(!code.matches("[0-9]{6}")){input.setError("6자리를 입력하세요.");return;}
            input.setText("");start(binding?"bindconfirm":deleting?"delete_confirm":"confirm",null,choice,code);
        };
        Button apply=deleting?removeButton("삭제 확인",submit):button(binding?"등록 확인":"변경 확인",true,submit);
        line.addView(apply);add(line);
        timeout=()->{ticket=null;fail(binding?pairError("expired"):error("expired"));};
        main.postDelayed(timeout,60000);
    }
}
