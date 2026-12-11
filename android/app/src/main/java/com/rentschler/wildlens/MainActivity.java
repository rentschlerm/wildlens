package com.rentschler.wildlens;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.MediaStore;
import android.util.Base64;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import androidx.core.content.FileProvider;

import org.json.JSONArray;
import org.json.JSONObject;
import org.tensorflow.lite.Interpreter;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

/**
 * Wildlens shell.
 * The app itself is web/index.html in the GitHub repo. A copy ships inside the APK,
 * and the newest version is downloaded from the repo on launch, so content and
 * features update without reinstalling. This class only adds what a web page
 * can't do well: camera/gallery photos and the Pl@ntNet upload.
 */
public class MainActivity extends Activity {

    private static final String UPDATE_URL =
            "https://raw.githubusercontent.com/rentschlerm/wildlens/main/web/index.html";
    private static final String BASE_URL = "https://wildlens.app/";
    private static final String CACHE_FILE = "index.html";
    private static final long CHECK_EVERY_MS = 2 * 60 * 1000;
    private static final int REQ_CAMERA = 11;
    private static final int REQ_GALLERY = 12;
    private static final int MAX_SIDE = 1280;
    private static final String MODEL = "cebu";
    private static final String MODEL_URL =
            "https://github.com/rentschlerm/wildlens/releases/download/model-" + MODEL + "/";

    private final Object modelLock = new Object();
    private Interpreter tflite = null;
    private JSONObject modelMeta = null;
    private boolean modelChecked = false;

    private WebView web;
    private String current = "";
    private String pending = null;
    private long lastCheck = 0;
    private File cameraFile = null;
    private byte[] photoJpeg = null;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        web = new WebView(this);
        setContentView(web);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setCacheMode(WebSettings.LOAD_DEFAULT);
        s.setTextZoom(100);

        web.addJavascriptInterface(new Bridge(), "WildlensApp");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if (u.toString().startsWith(BASE_URL)) return false;
                openExternal(u);
                return true;
            }
        });

        if (state != null) {
            String cf = state.getString("cameraFile");
            if (cf != null) cameraFile = new File(cf);
        }

        new Thread(this::loadModel).start();

        current = readSaved();
        if (current == null) current = readAsset();
        show(current);
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (cameraFile != null) out.putString("cameraFile", cameraFile.getAbsolutePath());
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (lastCheck == 0 || SystemClock.elapsedRealtime() - lastCheck > CHECK_EVERY_MS) checkForUpdate();
        if (!modelChecked) { modelChecked = true; new Thread(this::checkModelUpdate).start(); }
    }

    @Override
    public void onBackPressed() {
        web.evaluateJavascript("(window.wlBack&&window.wlBack())?1:0", r -> {
            if (!"1".equals(r)) MainActivity.super.onBackPressed();
        });
    }

    private void show(String html) {
        web.loadDataWithBaseURL(BASE_URL, html, "text/html", "utf-8", null);
    }

    private void openExternal(Uri u) {
        try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) { }
    }

    private void js(String code) {
        runOnUiThread(() -> web.evaluateJavascript(code, null));
    }

    // ---------------------------------------------------------------- photos

    private void pickImage(String source) {
        if ("camera".equals(source)) {
            try {
                File dir = new File(getCacheDir(), "photos");
                dir.mkdirs();
                cameraFile = new File(dir, "scan.jpg");
                Uri out = FileProvider.getUriForFile(this, "com.rentschler.wildlens.files", cameraFile);
                Intent i = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
                i.putExtra(MediaStore.EXTRA_OUTPUT, out);
                i.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivityForResult(i, REQ_CAMERA);
                return;
            } catch (ActivityNotFoundException e) {
                js("window.wlImageError&&window.wlImageError('No camera app found. Choose a photo from the gallery instead.')");
            } catch (Exception e) {
                js("window.wlImageError&&window.wlImageError('Could not open the camera.')");
            }
            return;
        }
        Intent i = new Intent(Intent.ACTION_GET_CONTENT);
        i.setType("image/*");
        i.addCategory(Intent.CATEGORY_OPENABLE);
        try {
            startActivityForResult(Intent.createChooser(i, "Choose a plant photo"), REQ_GALLERY);
        } catch (Exception e) {
            js("window.wlImageError&&window.wlImageError('Could not open the gallery.')");
        }
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK) return;
        final Uri src;
        if (req == REQ_CAMERA && cameraFile != null && cameraFile.exists()) src = Uri.fromFile(cameraFile);
        else if (req == REQ_GALLERY && data != null && data.getData() != null) src = data.getData();
        else return;

        new Thread(() -> {
            try {
                Bitmap bmp = loadScaled(src, MAX_SIDE);
                if (bmp == null) throw new Exception("decode");
                ByteArrayOutputStream full = new ByteArrayOutputStream();
                bmp.compress(Bitmap.CompressFormat.JPEG, 88, full);
                photoJpeg = full.toByteArray();

                float k = Math.min(1f, 720f / Math.max(bmp.getWidth(), bmp.getHeight()));
                Bitmap small = k < 1f
                        ? Bitmap.createScaledBitmap(bmp, Math.round(bmp.getWidth() * k), Math.round(bmp.getHeight() * k), true)
                        : bmp;
                ByteArrayOutputStream prev = new ByteArrayOutputStream();
                small.compress(Bitmap.CompressFormat.JPEG, 75, prev);
                String dataUrl = "data:image/jpeg;base64," + Base64.encodeToString(prev.toByteArray(), Base64.NO_WRAP);
                js("window.wlImage&&window.wlImage(" + JSONObject.quote(dataUrl) + ")");
            } catch (Exception e) {
                js("window.wlImageError&&window.wlImageError('Could not read that photo. Try another one.')");
            }
        }).start();
    }

    private Bitmap loadScaled(Uri uri, int maxSide) throws Exception {
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        try (InputStream in = getContentResolver().openInputStream(uri)) { BitmapFactory.decodeStream(in, null, o); }
        int sample = 1;
        while (Math.max(o.outWidth, o.outHeight) / (sample * 2) >= maxSide) sample *= 2;
        BitmapFactory.Options o2 = new BitmapFactory.Options();
        o2.inSampleSize = sample;
        Bitmap b;
        try (InputStream in = getContentResolver().openInputStream(uri)) { b = BitmapFactory.decodeStream(in, null, o2); }
        if (b == null) return null;

        int rotate = 0;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            int ori = new ExifInterface(in).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
            if (ori == ExifInterface.ORIENTATION_ROTATE_90) rotate = 90;
            else if (ori == ExifInterface.ORIENTATION_ROTATE_180) rotate = 180;
            else if (ori == ExifInterface.ORIENTATION_ROTATE_270) rotate = 270;
        } catch (Exception ignored) { }

        float k = Math.min(1f, (float) maxSide / Math.max(b.getWidth(), b.getHeight()));
        if (k < 1f || rotate != 0) {
            Matrix m = new Matrix();
            if (k < 1f) m.postScale(k, k);
            if (rotate != 0) m.postRotate(rotate);
            b = Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), m, true);
        }
        return b;
    }

    // ---------------------------------------------------------------- Pl@ntNet

    private void identify(String apiKey, String project, String lang) {
        final byte[] img = photoJpeg;
        new Thread(() -> {
            int code = 0;
            String body = "";
            try {
                if (img == null) throw new Exception("no photo");
                String key = (apiKey == null || apiKey.trim().isEmpty()) ? BuildConfig.PLANTNET_KEY : apiKey.trim();
                String q = "https://my-api.plantnet.org/v2/identify/" + URLEncoder.encode(project, "UTF-8")
                        + "?api-key=" + URLEncoder.encode(key, "UTF-8")
                        + "&lang=" + URLEncoder.encode(lang, "UTF-8")
                        + "&nb-results=5&include-related-images=true";
                String boundary = "----wildlens" + System.currentTimeMillis();
                HttpURLConnection c = (HttpURLConnection) new URL(q).openConnection();
                c.setConnectTimeout(15000);
                c.setReadTimeout(45000);
                c.setDoOutput(true);
                c.setRequestMethod("POST");
                c.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);
                try (DataOutputStream out = new DataOutputStream(c.getOutputStream())) {
                    out.writeBytes("--" + boundary + "\r\n");
                    out.writeBytes("Content-Disposition: form-data; name=\"organs\"\r\n\r\nauto\r\n");
                    out.writeBytes("--" + boundary + "\r\n");
                    out.writeBytes("Content-Disposition: form-data; name=\"images\"; filename=\"photo.jpg\"\r\n");
                    out.writeBytes("Content-Type: image/jpeg\r\n\r\n");
                    out.write(img);
                    out.writeBytes("\r\n--" + boundary + "--\r\n");
                }
                code = c.getResponseCode();
                InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
                body = in != null ? readAll(in) : "";
                c.disconnect();
            } catch (Exception e) {
                code = 0;
                body = "";
            }
            js("window.wlIdentifyResult&&window.wlIdentifyResult(" + code + "," + JSONObject.quote(body) + ")");
        }).start();
    }

    // ---------------------------------------------------------------- JS bridge

    private class Bridge {
        @JavascriptInterface
        public void pickImage(String source) { runOnUiThread(() -> MainActivity.this.pickImage(source)); }

        @JavascriptInterface
        public void identify(String apiKey, String project, String lang) { MainActivity.this.identify(apiKey, project, lang); }

        @JavascriptInterface
        public void classify() { new Thread(MainActivity.this::classify).start(); }

        @JavascriptInterface
        public boolean hasModel() { synchronized (modelLock) { return tflite != null; } }

        @JavascriptInterface
        public boolean hasBuiltInKey() { return !BuildConfig.PLANTNET_KEY.isEmpty(); }

        @JavascriptInterface
        public void openUrl(String url) { runOnUiThread(() -> openExternal(Uri.parse(url))); }

        @JavascriptInterface
        public void reload() {
            runOnUiThread(() -> {
                if (pending != null) { current = pending; pending = null; }
                show(current);
            });
        }

        @JavascriptInterface
        public String version() {
            try { return getPackageManager().getPackageInfo(getPackageName(), 0).versionName; }
            catch (Exception e) { return ""; }
        }
    }

    // ---------------------------------------------------------------- on-device model

    /** Loads the newest model: a downloaded one if present, otherwise the copy bundled in the APK. */
    private void loadModel() {
        try {
            File dir = new File(getFilesDir(), "model");
            File mf = new File(dir, MODEL + ".tflite"), lf = new File(dir, MODEL + ".labels.json");
            MappedByteBuffer buf;
            String labels;
            if (mf.exists() && lf.exists()) {
                try (FileInputStream in = new FileInputStream(mf)) {
                    buf = in.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, mf.length());
                }
                try (InputStream in = new FileInputStream(lf)) { labels = readAll(in); }
            } else {
                android.content.res.AssetFileDescriptor fd = getAssets().openFd("model/" + MODEL + ".tflite");
                try (FileInputStream in = new FileInputStream(fd.getFileDescriptor())) {
                    buf = in.getChannel().map(FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getDeclaredLength());
                }
                try (InputStream in = getAssets().open("model/" + MODEL + ".labels.json")) { labels = readAll(in); }
            }
            Interpreter.Options o = new Interpreter.Options();
            o.setNumThreads(4);
            Interpreter it = new Interpreter(buf, o);
            JSONObject meta = new JSONObject(labels);
            synchronized (modelLock) {
                if (tflite != null) tflite.close();
                tflite = it;
                modelMeta = meta;
            }
        } catch (Exception e) {
            // No model yet: the app falls back to online identification.
        }
    }

    /** Downloads a newer model from the GitHub release, if one was published. */
    private void checkModelUpdate() {
        try {
            String labels = httpGetString(MODEL_URL + MODEL + ".labels.json");
            if (labels == null) return;
            String version = new JSONObject(labels).optString("version", "");
            synchronized (modelLock) {
                if (modelMeta != null && version.equals(modelMeta.optString("version"))) return;
            }
            File dir = new File(getFilesDir(), "model");
            dir.mkdirs();
            File tmp = new File(dir, MODEL + ".tflite.tmp");
            HttpURLConnection c = (HttpURLConnection) new URL(MODEL_URL + MODEL + ".tflite").openConnection();
            c.setConnectTimeout(15000);
            c.setReadTimeout(60000);
            if (c.getResponseCode() != 200) return;
            try (InputStream in = c.getInputStream(); FileOutputStream out = new FileOutputStream(tmp)) {
                byte[] b = new byte[65536];
                int n;
                while ((n = in.read(b)) > 0) out.write(b, 0, n);
            }
            c.disconnect();
            if (tmp.length() < 100_000) { tmp.delete(); return; }
            synchronized (modelLock) {
                if (tflite != null) { tflite.close(); tflite = null; }
                tmp.renameTo(new File(dir, MODEL + ".tflite"));
                try (FileOutputStream out = new FileOutputStream(new File(dir, MODEL + ".labels.json"))) {
                    out.write(labels.getBytes(StandardCharsets.UTF_8));
                }
            }
            loadModel();
        } catch (Exception ignored) { }
    }

    /** Runs the on-device model on the last photo and reports the top guesses to the page. */
    private void classify() {
        JSONObject res = new JSONObject();
        try {
            byte[] img = photoJpeg;
            synchronized (modelLock) {
                if (tflite == null || modelMeta == null || img == null) throw new Exception("no model");
                int size = modelMeta.optInt("input", 224);
                JSONArray labels = modelMeta.getJSONArray("labels");

                Bitmap b = BitmapFactory.decodeByteArray(img, 0, img.length);
                int s = Math.min(b.getWidth(), b.getHeight());
                Bitmap sq = Bitmap.createBitmap(b, (b.getWidth() - s) / 2, (b.getHeight() - s) / 2, s, s);
                Bitmap in = Bitmap.createScaledBitmap(sq, size, size, true);
                int[] px = new int[size * size];
                in.getPixels(px, 0, size, 0, 0, size, size);
                ByteBuffer input = ByteBuffer.allocateDirect(4 * size * size * 3).order(ByteOrder.nativeOrder());
                for (int p : px) {
                    input.putFloat((p >> 16) & 0xFF);
                    input.putFloat((p >> 8) & 0xFF);
                    input.putFloat(p & 0xFF);
                }
                input.rewind();
                float[][] out = new float[1][labels.length()];
                tflite.run(input, out);

                Integer[] idx = new Integer[labels.length()];
                for (int i = 0; i < idx.length; i++) idx[i] = i;
                final float[] pr = out[0];
                Arrays.sort(idx, (x, y) -> Float.compare(pr[y], pr[x]));
                JSONArray top = new JSONArray();
                for (int i = 0; i < Math.min(5, idx.length); i++) {
                    top.put(new JSONObject().put("s", labels.getString(idx[i])).put("p", (double) pr[idx[i]]));
                }
                res.put("ok", true)
                   .put("top", top)
                   .put("threshold", modelMeta.optDouble("threshold", 0.6))
                   .put("version", modelMeta.optString("version"))
                   .put("region", modelMeta.optString("region"));
            }
        } catch (Exception e) {
            try { res.put("ok", false); } catch (Exception ignored) { }
        }
        js("window.wlLocalResult&&window.wlLocalResult(" + JSONObject.quote(res.toString()) + ")");
    }

    private static String httpGetString(String url) {
        try {
            HttpURLConnection c = (HttpURLConnection) new URL(url + "?t=" + System.currentTimeMillis()).openConnection();
            c.setConnectTimeout(10000);
            c.setReadTimeout(20000);
            c.setUseCaches(false);
            if (c.getResponseCode() != 200) return null;
            String s = readAll(c.getInputStream());
            c.disconnect();
            return s;
        } catch (Exception e) {
            return null;
        }
    }

    // ---------------------------------------------------------------- self-update

    /** Downloads the latest web/index.html; saves it and tells the page an update is ready. */
    private void checkForUpdate() {
        lastCheck = SystemClock.elapsedRealtime();
        new Thread(() -> {
            try {
                HttpURLConnection c = (HttpURLConnection)
                        new URL(UPDATE_URL + "?t=" + System.currentTimeMillis()).openConnection();
                c.setConnectTimeout(8000);
                c.setReadTimeout(20000);
                c.setUseCaches(false);
                c.setRequestProperty("Cache-Control", "no-cache");
                if (c.getResponseCode() != 200) return;
                String html = readAll(c.getInputStream());
                c.disconnect();
                if (html.length() < 2000 || !html.contains("<!DOCTYPE html") || !html.contains("</html>")) return;
                if (html.equals(current)) return;
                save(html);
                pending = html;
                js("window.wlUpdateReady&&window.wlUpdateReady()");
            } catch (Exception ignored) {
                // Offline or GitHub unreachable: keep using the saved copy.
            }
        }).start();
    }

    private String readSaved() {
        File f = new File(getFilesDir(), CACHE_FILE);
        if (!f.exists()) return null;
        try (InputStream in = new FileInputStream(f)) { return readAll(in); } catch (Exception e) { return null; }
    }

    private String readAsset() {
        try (InputStream in = getAssets().open("index.html")) { return readAll(in); }
        catch (Exception e) { return "<!DOCTYPE html><html><body><p>Could not load Wildlens.</p></body></html>"; }
    }

    private void save(String html) {
        File tmp = new File(getFilesDir(), CACHE_FILE + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(html.getBytes(StandardCharsets.UTF_8));
        } catch (Exception e) { return; }
        tmp.renameTo(new File(getFilesDir(), CACHE_FILE));
    }

    private static String readAll(InputStream in) throws Exception {
        ByteArrayOutputStream b = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        int n;
        while ((n = in.read(buf)) > 0) b.write(buf, 0, n);
        return b.toString("UTF-8");
    }
}
