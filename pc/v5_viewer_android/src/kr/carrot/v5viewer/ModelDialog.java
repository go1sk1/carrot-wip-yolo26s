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

/** Local-only history. Neither the dashboard nor remote WebView receives the confirmation code. */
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
    private int generation;
    private boolean busy;
    private Runnable timeout;
    private final String protocol="carrot-turnlab-models-v1";

    ModelDialog(Activity a,String origin,BooleanSupplier session){
        super(a,android.R.style.Theme_Material_NoActionBar);
        owner=a;host=origin;connected=session;kst.setTimeZone(TimeZone.getTimeZone("Asia/Seoul"));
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
        if(!host.equals(Address.origin(host)))throw new IOException();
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
            if(rc==404||rc==405)return new JSONObject().put("error","upgrade");
            if(rc!=200)throw new IOException();
            JSONObject result=new JSONObject(new String(Report.read(c.getInputStream(),262144),StandardCharsets.UTF_8));
            if(!protocol.equals(result.optString("protocol")))throw new IOException();
            return result;
        }finally{c.disconnect();}
    }
    private void start(String action,String revision,JSONObject choice,String code){
        if(busy)return;
        if(!connected.getAsBoolean()){fail("연결이 바뀌었습니다. 닫고 다시 열어 주세요.");return;}
        int round=++generation;
        busy=true;refresh.setEnabled(false);content.removeAllViews();scroll.scrollTo(0,0);
        showMessage(action.equals("list")?"콤마에 저장된 모델을 확인하고 있습니다…":action.equals("prepare")?
            "모델 무결성과 시동 상태를 확인하고 있습니다…":"선택한 모델을 적용하고 있습니다…",BLUE);
        final String id=ticket;
        if("confirm".equals(action)){ticket=null;main.removeCallbacks(timeout);}
        new Thread(()->{
            try{
                JSONObject query=new JSONObject().put("action",action);
                if("prepare".equals(action))query.put("revision",revision).put("target",choice.getString("id"));
                if("confirm".equals(action))query.put("ticket",id).put("code",code);
                if(!connected.getAsBoolean())throw new IOException();
                JSONObject reply=post(query);
                main.post(()->{
                    if(round!=generation||!isShowing()){
                        if(reply.has("ticket")){ticket=reply.optString("ticket");cancelTicket();}
                        return;
                    }
                    busy=false;refresh.setEnabled(true);
                    if(!connected.getAsBoolean()){fail("콤마 연결이 바뀌었습니다. 다시 연결해 현재 버전을 확인하세요.");return;}
                    try{
                        if(reply.has("error"))fail(error(reply.optString("error")));
                        else if(action.equals("prepare"))confirm(reply,choice);
                        else list(reply,action.equals("confirm"));
                    }catch(Exception invalid){fail("콤마의 응답을 확인할 수 없습니다. 새로고침해 주세요.");}
                });
            }catch(Exception e){
                main.post(()->{if(round==generation&&isShowing())fail("응답을 받지 못했습니다. 새로고침해 현재 버전을 확인하세요.");});
            }
        },"v5-models").start();
    }
    private void fail(String message){
        busy=false;refresh.setEnabled(true);content.removeAllViews();showMessage(message,AMBER);
    }
    private String error(String type){
        switch(type){
            case "upgrade":return "콤마의 carrot-wip-hybrid를 학습 결과 관리 지원 버전으로 업데이트하세요.";
            case "offroad":return "시동과 주행보조를 끈 뒤 잠시 기다렸다가 새로고침하세요.";
            case "busy":return "콤마에서 모델을 사용하거나 저장 중입니다. 잠시 뒤 새로고침하세요.";
            case "signals":return "콤마가 시동 상태를 확인하지 못했습니다. 연결 상태를 확인하고 다시 시도하세요.";
            case "approval":return "새 모델의 조향용 등록이 끝나지 않았습니다. 콤마에서 등록을 완료하세요.";
            case "forbidden":return "같은 사설망에서 일반 모드로 실행 중인 콤마에 연결하세요.";
            case "missing":return "콤마에 등록된 학습 결과가 없습니다.";
            case "pending":return "이미 요청한 확인 번호가 있습니다. 최대 60초 뒤 다시 시도하세요.";
            case "expired":return "확인 시간이 지났습니다. 목록을 새로고침한 뒤 다시 선택하세요.";
            case "wrong_code":return "번호가 일치하지 않습니다. 새로고침하고 모델을 다시 선택하세요.";
            case "outdated":return "등록 정보가 변경됐습니다. 새로고침해 다시 선택하세요.";
            default:return "모델 파일이나 등록 정보를 확인할 수 없습니다. 새로고침해 현재 버전을 확인하세요.";
        }
    }
    private static String digest(JSONObject data,String name)throws JSONException{
        String value=data.getString(name);
        if(!value.matches("[a-f0-9]{64}"))throw new JSONException("id");return value;
    }
    private String date(JSONObject data)throws JSONException{return kst.format(new Date(data.getLong("ms")));}
    private void pcResult(JSONObject pc,String rev,Set<String> registered)throws JSONException{
        String sha=digest(pc,"id");
        if(registered.contains(sha)||pc.getInt("format")!=5)throw new JSONException("pc model");
        int courses=pc.getInt("courses"),turns=pc.getInt("turns"),drives=pc.getInt("drives");
        if(courses<0||turns<1||drives<2||pc.getLong("ms")<=0)throw new JSONException("pc data");
        LinearLayout card=box(LinearLayout.HORIZONTAL);card.setBackground(bg(0xff102c43,0xff3484b7));
        card.setPadding(dp(16),dp(12),dp(13),dp(12));
        LinearLayout left=box(LinearLayout.VERTICAL);
        left.addView(label("새 PC 학습 결과",16,BLUE,true));
        left.addView(label(date(pc)+"  ·  "+sha.substring(0,8),18,WHITE,true));
        String detail="주행 "+drives+"회  ·  회전 "+turns+"건";
        if(courses>0)detail+=String.format(Locale.KOREA,"  ·  %,d코스",courses);
        left.addView(label(detail,14,MUTED,false));
        JSONObject comparison=pc.optJSONObject("comparison");
        if(comparison!=null){
            double before=comparison.getDouble("before"),after=comparison.getDouble("after");
            if(!Double.isFinite(before)||!Double.isFinite(after)||before<0||after<0)throw new JSONException("comparison");
            String prev=digest(comparison,"previous").substring(0,8);
            left.addView(label(String.format(Locale.KOREA,"PC 기록 비교  ·  3초 뒤 위치 오차  %.2f → %.2f m  (%s 대비)",before,after,prev),
                13,after>before?AMBER:MUTED,false));
        }
        card.addView(left,new LinearLayout.LayoutParams(0,-2,1));
        card.addView(button("콤마에 적용",true,v->{expected=sha;start("prepare",rev,pc,null);}));
        add(card);
    }
    private void list(JSONObject data,boolean applied)throws JSONException{
        String rev=digest(data,"revision"),current=digest(data,"current"),latest=digest(data,"latest");
        if(applied&&!current.equals(expected))throw new JSONException("mismatch");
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
        if(active==null)throw new JSONException("selection");
        showMessage((applied?"변경 완료 · 다음 시작부터 적용  |  ":"현재  ")+date(active)+"  ·  "+
            current.substring(0,8)+"  |  "+(assisted?"조향보조":"관찰 전용"),applied?GREEN:BLUE);
        if(!data.has("pc"))add(label("PC 결과를 받으려면 콤마의 carrot-wip-hybrid를 업데이트하세요.",14,AMBER,false));
        else if(data.optBoolean("pc_error"))add(label("PC 결과의 파일을 확인할 수 없습니다. PC에서 다시 전송해 주세요.",14,AMBER,false));
        else if(data.isNull("pc"))add(label("콤마에 도착한 새 PC 결과가 없습니다. 전송이 끝나면 새로고침하세요.",14,MUTED,false));
        else pcResult(data.getJSONObject("pc"),rev,ids);
        add(label("콤마에 보관된 버전  ·  "+records.length()+"개",14,MUTED,true));
        for(int i=0;i<records.length();i++){
            JSONObject row=records.getJSONObject(i);String sha=digest(row,"id");
            boolean selected=current.equals(sha),newest=latest.equals(sha);
            LinearLayout card=box(LinearLayout.HORIZONTAL);card.setBackground(bg(selected?0xff102f3a:PANEL,selected?0xff327d82:LINE));
            card.setPadding(dp(16),dp(11),dp(13),dp(11));
            LinearLayout left=box(LinearLayout.VERTICAL);
            left.addView(label(date(row),18,WHITE,true));
            String meta=(newest?"최신  ·  ":"")+(row.getBoolean("legacy")?"기존 파일  ·  ":"")+sha.substring(0,8);
            left.addView(label(meta,14,newest?BLUE:MUTED,false));
            card.addView(left,new LinearLayout.LayoutParams(0,-2,1));
            if(!row.getBoolean("available"))card.addView(label("파일 확인 필요",14,AMBER,true));
            else if(selected)card.addView(label("현재 선택",16,GREEN,true));
            else if(assisted&&!row.getBoolean("approved"))card.addView(label("관찰 전용",14,MUTED,true));
            else card.addView(button(newest?"최신 버전으로 복귀":"이 버전으로 롤백",newest,v->{
                expected=sha;start("prepare",rev,row,null);
            }));
            add(card);
        }
        add(label("한국 시각 기준입니다. 변경하면 기존 모델이 자동 보관되고 속도 설정은 유지됩니다.",13,MUTED,false));
    }
    private void confirm(JSONObject reply,JSONObject choice)throws JSONException{
        ticket=reply.getString("ticket");
        if(!ticket.matches("[0-9a-f]{32}"))throw new JSONException("ticket");
        showMessage("선택한 모델   "+date(choice)+"   ·   "+expected.substring(0,8),BLUE);
        if(choice.has("format")){
            add(label("새 PC 결과를 검토한 뒤 승인하세요. PC 비교는 실차 검증을 대신하지 않습니다.",15,AMBER,true));
            add(label("기존 모델은 자동 보관됩니다. 현재 조향보조 설정을 유지하며 폐쇄코스용으로 사용합니다.",14,MUTED,false));
        }
        add(label("콤마 화면에서 날짜와 번호를 확인하세요",19,WHITE,true));
        add(label("대상이 일치하면 60초 안에 확인 번호 6자리를 입력하세요. 다음 시작부터 적용됩니다.",14,MUTED,false));
        LinearLayout line=box(LinearLayout.HORIZONTAL);
        EditText input=new EditText(owner);input.setHint("확인 번호");input.setHintTextColor(MUTED);
        input.setTextColor(WHITE);input.setTextSize(22);input.setGravity(Gravity.CENTER);
        input.setFilters(new InputFilter[]{new InputFilter.LengthFilter(6)});
        input.setInputType(InputType.TYPE_CLASS_NUMBER);input.setSingleLine(true);
        input.setSaveEnabled(false);input.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        line.addView(input,new LinearLayout.LayoutParams(0,-2,1));
        line.addView(button("취소",false,v->load()));line.addView(new Space(owner),dp(10),1);
        Button apply=button("변경 확인",true,v->{
            String code=input.getText().toString();
            if(!code.matches("[0-9]{6}")){input.setError("6자리를 입력하세요.");return;}
            input.setText("");start("confirm",null,choice,code);
        });
        line.addView(apply);add(line);
        timeout=()->{ticket=null;fail(error("expired"));};
        main.postDelayed(timeout,60000);
    }
}
