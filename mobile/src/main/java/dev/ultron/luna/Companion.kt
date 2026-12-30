package dev.ultron.luna

import android.content.*
import android.media.*
import android.os.*
import android.speech.tts.TextToSpeech
import android.util.Base64
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.Proxy
import java.util.*
import java.util.concurrent.Executors

object Companion {
    lateinit var prefs:SharedPreferences
    private lateinit var app:Context
    private val main=Handler(Looper.getMainLooper())
    private val io=Executors.newSingleThreadExecutor()
    private val audio=Executors.newSingleThreadExecutor()
    private val listeners=mutableSetOf<()->Unit>()
    private var player:MediaPlayer?=null
    private var tts:TextToSpeech?=null
    private var levels=doubleArrayOf()
    private var generation=0
    private var pending=""
    private var polling=false
    private var connected=false
    var mode="idle"
    var status="Waiting for Ultron"
    var reply="Tap my head or drag me down. Pair with Ultron to start a conversation."
    var token=""
    var voice=true
    var speakingLuna=false
    var celebrateUntil=0L
    val paired get()=token.isNotEmpty()
    val online get()=connected && paired
    fun init(context:Context) {
        if (::prefs.isInitialized) return
        app=context.applicationContext
        prefs=app.getSharedPreferences("luna",Context.MODE_PRIVATE)
        token=prefs.getString("token","")!!
        pending=prefs.getString("pending","")!!
        if(paired) reply=if(pending.isEmpty()) "Tap my head or drag me down. Ask me anything!" else "Checking your request…"
        voice=prefs.getBoolean("voice",true)
    }
    fun subscribe(fn:()->Unit){
        listeners.add(fn)
        fn()
        if(listeners.size==1) main.post(poll)
    }
    fun unsubscribe(fn:()->Unit){
        listeners.remove(fn)
        if(listeners.isEmpty()) main.removeCallbacks(poll)
    }
    private fun notifyViews()=listeners.toList().forEach { it() }
    private class Failure(val code:Int):Exception()
    private fun post(path:String, body:JSONObject, key:String):JSONObject {
        val c=URL("http://127.0.0.1:48762/"+path).openConnection(Proxy.NO_PROXY) as HttpURLConnection
        try {
            c.requestMethod="POST"
            c.instanceFollowRedirects=false
            c.connectTimeout=2500
            c.readTimeout=if(path=="voice") 28000 else 6000
            c.doOutput=true
            c.setRequestProperty("Content-Type","application/json")
            if(key.isNotEmpty()) c.setRequestProperty("Authorization","Bearer "+key)
            val bytes=body.toString().toByteArray()
            c.setFixedLengthStreamingMode(bytes.size)
            c.outputStream.use { it.write(bytes) }
            if(c.responseCode!=200) throw Failure(c.responseCode)
            return JSONObject(c.inputStream.bufferedReader().use { it.readText() })
        } finally { c.disconnect() }
    }
    private fun request(path:String,body:JSONObject,done:(JSONObject)->Unit) {
        val key=token
        io.execute {
            val result=runCatching { post(path,body,key) }
            main.post {
                if(path=="state") polling=false
                if(key!=token) return@post
                result.onSuccess {
                    connected=true
                    done(it)
                }.onFailure {
                    val code=(it as? Failure)?.code
                    if(code==401) forget()
                    if(code!=409) connected=false
                    val message=when(code){
                        403 -> "Check the pairing code or restart the PC link."
                        401 -> "Session ended. Pair with Ultron again."
                        409 -> "Ultron is busy. Check status or use a handoff."
                        else -> "SSH link unavailable. Check Termux and the PC."
                    }
                    if(path!="state" || code==401) reply=message
                    status=message
                    mode="idle"
                }
                notifyViews()
            }
        }
    }
    fun pair(pin:String){
        if(pin.length!=8) {reply="Enter the eight digits from your PC."; notifyViews();return}
        status="Pairing…"
        notifyViews()
        request("pair",JSONObject().put("code",pin)) {
            token=it.getString("token")
            prefs.edit().putString("token",token).apply()
            status="Connected"
            reply="Hi! I'm Luna. What shall we work on?"
            celebrateUntil=SystemClock.elapsedRealtime()+2200
        }
    }
    fun forget(){
        silence()
        token=""
        pending=""
        connected=false
        mode="idle"
        status="Waiting for Ultron"
        reply="Pair again from a new PC session."
        prefs.edit().remove("token").remove("pending").apply()
        notifyViews()
    }
    private val poll=object:Runnable {
        override fun run(){
            if(listeners.isEmpty()) return
            if(paired && !polling){
                polling=true
                val id=pending
                request("state",JSONObject().put("id",id)) { data ->
                    mode=data.optString("mode","idle")
                    status=if(data.optBoolean("busy")) data.optString("presenter")+"  ·  "+data.optString("status") else "Ultron connected"
                    val job=data.optJSONObject("job")
                    if(id.isNotEmpty() && pending==id && job!=null && job.optBoolean("done")){
                        pending=""
                        prefs.edit().remove("pending").apply()
                        reply=job.optString("text")
                        celebrateUntil=SystemClock.elapsedRealtime()+1400
                        if(voice && listeners.isNotEmpty()) speak(id,reply,job.optBoolean("luna",true))
                    }
                }
            }
            main.postDelayed(this,if(online) 1100 else 3000)
        }
    }
    fun send(text:String){
        if(!paired || text.isBlank()) return
        silence()
        val id=UUID.randomUUID().toString()
        val previous=pending
        reply="Sending…"
        notifyViews()
        request("ask",JSONObject().put("id",id).put("text",text)) {
            if(previous.isNotEmpty() && pending==previous){
                request("state",JSONObject().put("id",id)){ s ->
                    reply=s.optJSONObject("job")?.optString("text") ?: s.optString("status")
                }
            } else {
                pending=id
                prefs.edit().putString("pending",id).apply()
                reply="Working on it…"
            }
        }
    }
    fun silence(){
        generation++
        player?.release()
        player=null
        tts?.stop()
        speakingLuna=false
    }
    fun amplitude():Double {
        val p=player ?: return if(tts?.isSpeaking==true) .45+.4*kotlin.math.sin(SystemClock.elapsedRealtime()*.028) else -1.0
        if(!p.isPlaying || levels.isEmpty()) return -1.0
        return levels[(p.currentPosition.toLong()*levels.size/p.duration.coerceAtLeast(1)).toInt().coerceIn(levels.indices)]
    }
    private fun fallback(text:String,n:Int) {
        fun play(){
            if(n==generation) {
                tts?.language=Locale.US
                tts?.setPitch(if(speakingLuna)1.18f else .91f)
                tts?.speak(text.take(650),TextToSpeech.QUEUE_FLUSH,null,"luna")
            }
        }
        if(tts==null) tts=TextToSpeech(app){ if(it==TextToSpeech.SUCCESS)main.post {play()} }
        else play()
    }
    private fun speak(id:String,text:String,luna:Boolean){
        silence()
        val n=generation
        val key=token
        audio.execute {
            val clip=runCatching { post("voice",JSONObject().put("id",id),key) }.getOrNull()
            val file=runCatching {
                val bytes=Base64.decode(clip!!.getString("audio"),Base64.DEFAULT)
                File.createTempFile("reply", ".audio",app.cacheDir).apply { writeBytes(bytes) }
            }.getOrNull()
            main.post {
                if(n!=generation || !voice || listeners.isEmpty()){ file?.delete();return@post }
                speakingLuna=luna
                if(file==null) {fallback(text,n);return@post}
                try {
                    val arr=clip!!.getJSONArray("levels")
                    levels=DoubleArray(arr.length()){arr.getDouble(it)}
                    val p=MediaPlayer()
                    player=p
                    p.setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                    p.setDataSource(file.absolutePath)
                    p.setOnCompletionListener { silence() }
                    p.setOnErrorListener { _,_,_ -> silence();true }
                    p.prepare()
                    p.start()
                } catch(e:Exception){player?.release();player=null;fallback(text,n)}
                finally {file.delete()}
            }
        }
    }
}
