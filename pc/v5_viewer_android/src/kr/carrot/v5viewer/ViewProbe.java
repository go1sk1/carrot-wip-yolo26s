package kr.carrot.v5viewer;

import java.io.*;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.concurrent.TimeUnit;
import org.json.JSONArray;
import org.json.JSONObject;

/** A read-only service identity check; no redirects, proxies, or discovery broadcasts. */
public final class ViewProbe implements LanScanner.Probe {
    @Override public boolean matches(LanScanner.Target target, LanScanner.Cancellation cancellation) {
        Socket socket = null;
        try {
            if (cancellation.stopped()) return false;
            // Android may hide the hotspot interface for a saved LAN address.
            socket = target.newSocket();
            if (!cancellation.add(socket)) return false;
            long deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(1600);
            socket.connect(target.socketAddress(), 450);
            socket.setSoTimeout(700);
            socket.getOutputStream().write(("GET /api/turnlab/info HTTP/1.0\r\nHost: " + target.address + ":" + target.port + "\r\nAccept: application/json\r\nConnection: close\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
            BufferedInputStream input = new BufferedInputStream(socket.getInputStream());
            String status = line(input, socket, deadline, 256);
            if (!status.matches("HTTP/1\\.[01] 200(?: .*)?")) return false;
            int length = -1, headerBytes = 0;
            boolean json = false;
            for (;;) {
                String header = line(input, socket, deadline, 2048); headerBytes += header.length() + 2;
                if (headerBytes > 65536) return false;
                if (header.isEmpty()) break;
                int colon = header.indexOf(':'); if (colon <= 0) return false;
                String name = header.substring(0, colon).trim().toLowerCase(Locale.US);
                String value = header.substring(colon + 1).trim();
                if (name.equals("content-length")) {
                    if (length != -1) return false;
                    length = Integer.parseInt(value); if (length < 1) return false;
                }
                if (name.equals("transfer-encoding") || name.equals("content-encoding")) return false;
                if (name.equals("content-type")) json = value.toLowerCase(Locale.US).split(";", 2)[0].trim().equals("application/json");
            }
            if (!json) return false;
            ByteArrayOutputStream body = new ByteArrayOutputStream();
            byte[] block = new byte[1024];
            while (length < 0 || body.size() < length) {
                timeout(socket, deadline);
                int limit = length < 0 ? Math.min(block.length, 65537 - body.size()) : Math.min(block.length, length - body.size());
                int count = input.read(block, 0, limit);
                if (count < 0) break;
                body.write(block, 0, count);
                if (identity(new String(body.toByteArray(), StandardCharsets.UTF_8), target.port)) return true;
                if (body.size() > 65536 || cancellation.stopped()) return false;
            }
            if (length >= 0 && body.size() != length) return false;
            return identity(new String(body.toByteArray(), StandardCharsets.UTF_8), target.port);
        } catch (Exception ignored) { return false; }
        finally { if (socket != null) cancellation.remove(socket); }
    }
    public static boolean identity(String body,int port) {
        try { JSONObject value=new JSONObject(body);return port==7000&&"carrot-turnlab-view-v1".equals(value.optString("protocol"))&&value.optBoolean("read_only"); }
        catch (Exception invalid) { return false; }
    }
    private static String line(InputStream input, Socket socket, long deadline, int max) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int i = 0; i <= max; i++) {
            timeout(socket, deadline); int value = input.read();
            if (value < 0) throw new EOFException();
            if (value == '\n') {
                byte[] raw = bytes.toByteArray();
                if (raw.length == 0 || raw[raw.length - 1] != '\r') throw new IOException("HTTP line");
                return new String(raw, 0, raw.length - 1, StandardCharsets.US_ASCII);
            }
            bytes.write(value);
        }
        throw new IOException("HTTP header too long");
    }
    private static void timeout(Socket socket, long deadline) throws IOException {
        long remaining = TimeUnit.NANOSECONDS.toMillis(deadline - System.nanoTime());
        if (remaining <= 0) throw new java.net.SocketTimeoutException();
        socket.setSoTimeout((int) Math.min(700, Math.max(1, remaining)));
    }
}
