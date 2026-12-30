package kr.carrot.v5viewer;

import android.app.*;
import android.app.job.*;
import android.content.*;
import android.content.pm.PackageInstaller;
import android.os.*;
import java.io.*;
import java.util.concurrent.*;
import java.util.function.BooleanSupplier;
import org.json.*;

/** Only update this package. Installation is deferred while the viewer or an upload is active. */
public final class UpdateJob extends JobService {
    private static final int PERIODIC=5601,DEFERRED=5602;
    private static final long HOUR=3600000L;
    static final ExecutorService WORK=Executors.newSingleThreadExecutor();
    private static volatile int screens;
    private final java.util.Set<JobParameters> running=ConcurrentHashMap.newKeySet();

    static SharedPreferences prefs(Context c){return c.getSharedPreferences("viewer-updates",MODE_PRIVATE);}
    static boolean enabled(Context c){return prefs(c).getBoolean("automatic",true);}
    static void configure(Context c,boolean on){
        prefs(c).edit().putBoolean("automatic",on).apply();
        schedule(c);
    }
    static void schedule(Context c){
        JobScheduler jobs=c.getSystemService(JobScheduler.class);
        try{
            if(!enabled(c)){jobs.cancel(PERIODIC);jobs.cancel(DEFERRED);return;}
            if(jobs.getPendingJob(PERIODIC)==null)
                jobs.schedule(new JobInfo.Builder(PERIODIC,new ComponentName(c,UpdateJob.class))
                    .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY).setPeriodic(6*HOUR).setPersisted(true).build());
        }catch(RuntimeException unavailable){/* The foreground check is still available. */}
    }
    static void start(MainActivity activity){
        screens++;
        Context app=activity.getApplicationContext();
        schedule(app);
        if(!enabled(app))return;
        WORK.execute(()->{
            try{prepare(app,false,()->enabled(app));}catch(Exception ignored){/* Retry at the next check. */}
            activity.runOnUiThread(activity::updateReady);
            defer(app);
        });
    }
    static void stop(Context app){
        screens=Math.max(0,screens-1);
        defer(app);
    }
    static AppUpdate.Release cached(Context c){
        try{
            AppUpdate.Release r=new AppUpdate.Release(new JSONObject(prefs(c).getString("ready","")));
            if(r.code>AppUpdate.current(c)&&UpdateProvider.file(c).length()==r.size)return r;
        }catch(Exception ignored){}
        return null;
    }
    static boolean automatic(Context c,AppUpdate.Release r){
        return enabled(c)&&Build.VERSION.SDK_INT>=31&&c.getPackageManager().canRequestPackageInstalls()
            &&prefs(c).getInt("confirm",0)!=r.code;
    }
    static void defer(Context app){
        if(screens!=0||MainActivity.uploading()||!enabled(app))return;
        AppUpdate.Release r=cached(app);
        if(r==null||!automatic(app,r))return;
        try{
            JobScheduler jobs=app.getSystemService(JobScheduler.class);
            if(jobs.getPendingJob(DEFERRED)==null)
                jobs.schedule(new JobInfo.Builder(DEFERRED,new ComponentName(app,UpdateJob.class))
                    .setMinimumLatency(15000).setOverrideDeadline(90000).build());
        }catch(RuntimeException ignored){}
    }
    private static void prepare(Context app,boolean force,BooleanSupplier active)throws Exception{
        SharedPreferences p=prefs(app);
        long age=System.currentTimeMillis()-p.getLong("checked",0);
        if(!force&&age>=0&&age<HOUR/4)return;
        AppUpdate.Release release=AppUpdate.latest(app);
        if(!active.getAsBoolean())return;
        if(release.code>AppUpdate.current(app))AppUpdate.stage(app,release,active);
        if(active.getAsBoolean())p.edit().putLong("checked",System.currentTimeMillis()).apply();
    }
    private static boolean available(){return screens==0&&!MainActivity.uploading();}
    private static void install(Context app,AppUpdate.Release r,BooleanSupplier active)throws Exception{
        if(!available()||!automatic(app,r)||!active.getAsBoolean())return;
        SharedPreferences p=prefs(app);
        PackageInstaller installer=app.getPackageManager().getPackageInstaller();
        int previous=p.getInt("session",-1);
        if(previous>=0&&installer.getSessionInfo(previous)!=null){
            if(System.currentTimeMillis()-p.getLong("submitted",0)<HOUR)return;
            installer.abandonSession(previous);
        }
        File file=UpdateProvider.file(app);
        AppUpdate.validate(app,r,file,AppUpdate.current(app));
        PackageInstaller.SessionParams params=new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
        params.setAppPackageName(AppUpdate.PACKAGE);
        params.setSize(r.size);
        params.setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_NOT_REQUIRED);
        int id=installer.createSession(params);
        boolean committed=false;
        try(PackageInstaller.Session session=installer.openSession(id)){
            try(InputStream in=new FileInputStream(file);OutputStream out=session.openWrite("base.apk",0,r.size)){
                byte[] buf=new byte[32768];int n;
                while((n=in.read(buf))!=-1)out.write(buf,0,n);
                session.fsync(out);
            }
            Intent result=new Intent(app,Result.class).setAction(AppUpdate.PACKAGE+".INSTALL");
            PendingIntent callback=PendingIntent.getBroadcast(app,id,result,PendingIntent.FLAG_UPDATE_CURRENT|PendingIntent.FLAG_MUTABLE);
            if(!p.edit().putInt("session",id).putInt("version",r.code).putLong("submitted",System.currentTimeMillis()).commit())
                throw new IOException();
            if(!active.getAsBoolean()||!available()||!automatic(app,r))return;
            session.commit(callback.getIntentSender());
            committed=true;
        }finally{
            if(!committed){
                p.edit().remove("session").apply();
                installer.abandonSession(id);
            }
        }
    }
    @Override public boolean onStartJob(JobParameters job){
        running.add(job);
        Context app=getApplicationContext();
        BooleanSupplier active=()->running.contains(job)&&enabled(app);
        WORK.execute(()->{
            boolean retry=false;
            try{
                if(!active.getAsBoolean())return;
                if(job.getJobId()==PERIODIC)prepare(app,true,active);
                AppUpdate.Release r=cached(app);
                if(r!=null)install(app,r,active);
            }catch(IOException e){retry=job.getJobId()==PERIODIC;}
            catch(Exception ignored){/* Manual update remains available. */}
            finally{
                if(running.remove(job))jobFinished(job,retry);
            }
        });
        return true;
    }
    @Override public boolean onStopJob(JobParameters job){
        running.remove(job);
        return enabled(this)&&job.getJobId()==PERIODIC;
    }
    public static final class Result extends BroadcastReceiver {
        @Override public void onReceive(Context c,Intent event){
            SharedPreferences p=prefs(c);
            if(Intent.ACTION_MY_PACKAGE_REPLACED.equals(event.getAction())){
                p.edit().remove("session").remove("confirm").remove("checked").remove("ready").apply();
                UpdateProvider.file(c).delete();
                schedule(c);
                return;
            }
            int id=event.getIntExtra(PackageInstaller.EXTRA_SESSION_ID,-1);
            if(id<0||id!=p.getInt("session",-1))return;
            int status=event.getIntExtra(PackageInstaller.EXTRA_STATUS,PackageInstaller.STATUS_FAILURE);
            SharedPreferences.Editor edit=p.edit().remove("session");
            if(status!=PackageInstaller.STATUS_SUCCESS){
                // Never open an installer on top of the dashboard. Offer the same verified APK on next launch.
                edit.putInt("confirm",p.getInt("version",0));
            }
            edit.apply();
            if(status==PackageInstaller.STATUS_PENDING_USER_ACTION){
                try{c.getPackageManager().getPackageInstaller().abandonSession(id);}catch(RuntimeException ignored){}
            }
        }
    }
}
