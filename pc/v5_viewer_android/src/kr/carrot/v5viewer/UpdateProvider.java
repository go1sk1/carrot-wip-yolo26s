package kr.carrot.v5viewer;

import android.content.*;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.*;

/** Read-only URI grant for a single verified update, never an arbitrary cache path. */
public final class UpdateProvider extends ContentProvider {
    static final String TYPE="application/vnd.android.package-archive";
    static final Uri URI=Uri.parse("content://kr.carrot.v5viewer.update/CarrotV5Viewer.apk");
    static File file(Context c){return new File(c.getCacheDir(),"verified-v5.apk");}
    @Override public boolean onCreate(){return true;}
    @Override public String getType(Uri uri){return URI.equals(uri)?TYPE:null;}
    @Override public ParcelFileDescriptor openFile(Uri uri,String mode)throws FileNotFoundException{
        if(!URI.equals(uri)||!"r".equals(mode))throw new FileNotFoundException();
        return ParcelFileDescriptor.open(file(getContext()),ParcelFileDescriptor.MODE_READ_ONLY);
    }
    @Override public Cursor query(Uri uri,String[] projection,String selection,String[] args,String order){
        if(!URI.equals(uri))return null;
        MatrixCursor cursor=new MatrixCursor(projection==null?
            new String[]{OpenableColumns.DISPLAY_NAME,OpenableColumns.SIZE}:projection);
        MatrixCursor.RowBuilder row=cursor.newRow();
        for(String name:cursor.getColumnNames()){
            if(OpenableColumns.DISPLAY_NAME.equals(name))row.add("CarrotV5Viewer.apk");
            else if(OpenableColumns.SIZE.equals(name))row.add(file(getContext()).length());
            else row.add(null);
        }
        return cursor;
    }
    @Override public Uri insert(Uri u,ContentValues values){throw new UnsupportedOperationException();}
    @Override public int update(Uri u,ContentValues v,String s,String[] a){throw new UnsupportedOperationException();}
    @Override public int delete(Uri u,String s,String[] a){throw new UnsupportedOperationException();}
}
