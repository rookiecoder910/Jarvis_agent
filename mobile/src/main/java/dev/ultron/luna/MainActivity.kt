package dev.ultron.luna

import android.app.*
import android.content.*
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.*
import android.provider.Settings
import android.speech.RecognizerIntent
import android.text.*
import android.view.*
import android.view.inputmethod.EditorInfo
import android.widget.*

fun Context.dp(n:Int)=(n*resources.displayMetrics.density).toInt()
fun color(s:String)=Color.parseColor("#"+s)
class MainActivity:Activity(){
    private lateinit var status:TextView
    private lateinit var reply:TextView
    private lateinit var conversation:ScrollView
    private lateinit var field:EditText
    private lateinit var actions:LinearLayout
    private lateinit var send:Button
    private lateinit var voice:Button
    private lateinit var floatButton:Button
    private lateinit var pet:LunaView
    private lateinit var full:View
    private lateinit var mini:LunaView
    private var lastPair:Boolean?=null
    private var waitingForOverlay=false
    private fun shape(hex:String,r:Int)=GradientDrawable().apply {
        setColor(color(hex));cornerRadius=dp(r).toFloat()
    }
    private fun txt(s:String,size:Int,hex:String="FCF5FF")=TextView(this).apply{
        text=s;textSize=size.toFloat();setTextColor(color(hex));gravity=Gravity.CENTER_VERTICAL
        setLineSpacing(dp(2).toFloat(),1f)
    }
    private fun button(label:String,pink:Boolean=false,action:()->Unit)=Button(this).apply{
        text=label;isAllCaps=false;letterSpacing=0f;textSize=14f
        setTextColor(color(if(pink)"30162C" else "F7E7FB"))
        background=shape(if(pink)"FFBDDB" else "382D49",16)
        setPadding(dp(8),0,dp(8),0);minWidth=0;minimumWidth=0
        setOnClickListener {action()}
    }
    private fun row()=LinearLayout(this).apply {gravity=Gravity.CENTER_VERTICAL}
    private fun LinearLayout.slot(view:View,weight:Float=1f,height:Int=48) {
        addView(view,LinearLayout.LayoutParams(0,dp(height),weight).apply {if(childCount>0)leftMargin=dp(8)})
    }
    private val update:()->Unit={
        status.text=Companion.status
        status.setTextColor(color(if(Companion.online)"99E8CE" else "DBBEEB"))
        if(reply.text.toString()!=Companion.reply){
            reply.text=Companion.reply
            conversation.scrollTo(0,0)
        }
        val paired=Companion.paired
        if(lastPair!=paired){
            lastPair=paired
            field.setText("")
            field.hint=if(paired)"Ask Luna…" else "8-digit PC code"
            field.inputType=if(paired)InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES else InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD
            field.filters=arrayOf(InputFilter.LengthFilter(if(paired)2048 else 8))
            send.text=if(paired)"Send" else "Pair"
            actions.visibility=if(paired)View.VISIBLE else View.GONE
        }
        voice.text=if(Companion.voice)"Voice on" else "Muted"
        floatButton.text=if(FloatingLuna.running)"Hide pet" else "Float Luna"
    }
    override fun onCreate(state:Bundle?){
        super.onCreate(state)
        waitingForOverlay=state?.getBoolean("waitingForOverlay")?:false
        Companion.init(this)
        val root=LinearLayout(this).apply{
            orientation=LinearLayout.VERTICAL
            setBackgroundColor(color("15121F"))
            setOnApplyWindowInsetsListener { v,i ->
                val insets=if(Build.VERSION.SDK_INT>=30)
                    i.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime() or WindowInsets.Type.displayCutout())
                else null
                v.setPadding(dp(18)+(insets?.left?:0),dp(8)+(insets?.top?:i.systemWindowInsetTop),
                    dp(18)+(insets?.right?:0),dp(8)+(insets?.bottom?:i.systemWindowInsetBottom))
                i
            }
        }
        fun add(v:View,h:Int=-2,top:Int=12){
            root.addView(v,LinearLayout.LayoutParams(-1,if(h>0)dp(h) else h).apply{topMargin=dp(top)})
        }
        voice=button("") {
            Companion.voice=!Companion.voice
            Companion.prefs.edit().putBoolean("voice",Companion.voice).apply()
            if(!Companion.voice) Companion.silence()
            update()
        }
        val heading=row().apply {
            slot(txt("Luna",32).apply{typeface=Typeface.DEFAULT_BOLD},2f)
            slot(voice,1f,42)
        }
        add(heading,top=0)
        status=txt("",14).apply{maxLines=2;ellipsize=TextUtils.TruncateAt.END}
        add(status,top=2)
        pet=LunaView(this)
        val stage=FrameLayout(this).apply{
            background=GradientDrawable(GradientDrawable.Orientation.TL_BR,intArrayOf(color("493356"),color("261F3B"))).apply{cornerRadius=dp(26).toFloat()}
            addView(pet,FrameLayout.LayoutParams(-1,-1))
            addView(txt("✦",25,"FFD3E1"),FrameLayout.LayoutParams(-2,-2,Gravity.TOP or Gravity.START).apply{setMargins(dp(30),dp(30),0,0)})
            addView(txt("✧",30,"C9ACF8"),FrameLayout.LayoutParams(-2,-2,Gravity.END or Gravity.BOTTOM).apply{setMargins(0,0,dp(30),dp(36))})
        }
        add(stage,224,10)
        val label=txt("LUNA   /   ULTRON",11,"F4B1D2").apply{letterSpacing=.16f}
        add(label,top=14)
        reply=txt("",16).apply{setTextIsSelectable(true)}
        conversation=ScrollView(this).apply{
            addView(reply,FrameLayout.LayoutParams(-1,-2))
            isVerticalScrollBarEnabled=true
        }
        root.addView(conversation,LinearLayout.LayoutParams(-1,0,1f).apply{topMargin=dp(6)})
        field=EditText(this).apply{
            background=shape("262034",16);setTextColor(Color.WHITE);textSize=16f
            setHintTextColor(color("C6BAD3"));setPadding(dp(14),0,dp(10),0)
            setSingleLine(true);imeOptions=EditorInfo.IME_ACTION_SEND
            setOnEditorActionListener{_,_,_->submit();true}
        }
        send=button("Pair",true){submit()}
        add(row().apply {slot(field,2.7f,52);slot(send,1f,52)},top=16)
        actions=row().apply{
            slot(button("Speak"){listen()})
            slot(button("Status"){Companion.send("task status")})
            slot(button("Handoff"){handoff()})
        }
        add(actions)
        floatButton=button(""){
            if(FloatingLuna.running)toggleOverlay()
            else AlertDialog.Builder(this).setTitle("Float Luna")
                .setItems(arrayOf("Mini window  ·  Picture-in-picture","Transparent pet  ·  Overlay access")){_,i->
                    if(i==0)showMini() else toggleOverlay()
                }.setNegativeButton("Cancel",null).show()
        }
        val tools=row().apply{
            slot(floatButton)
            slot(button("Reactions"){gallery()})
            slot(button("Link"){linkInfo()})
        }
        add(tools)
        val hint=txt("Pat her head  ·  Drag down to tumble",13,"BBADC9").apply{gravity=Gravity.CENTER}
        add(hint)
        root.addOnLayoutChangeListener { v,_,_,_,_,_,_,_,_ ->
            val available=v.height-v.paddingTop-v.paddingBottom
            val compact=available<dp(490)
            heading.visibility=if(compact) View.GONE else View.VISIBLE
            hint.visibility=if(available<dp(650)) View.GONE else View.VISIBLE
            label.visibility=if(compact) View.GONE else View.VISIBLE
            tools.visibility=if(compact) View.GONE else View.VISIBLE
            val h=(available*(if(compact) .26f else .30f)).toInt().coerceIn(dp(54),dp(224))
            if(stage.layoutParams.height!=h)stage.layoutParams=stage.layoutParams.apply{height=h}
        }
        full=root
        mini=LunaView(this).apply{
            setBackgroundColor(color("292039"))
            visibility=View.GONE
        }
        setContentView(FrameLayout(this).apply{
            addView(root,FrameLayout.LayoutParams(-1,-1))
            addView(mini,FrameLayout.LayoutParams(-1,-1))
        })
        setMiniLayout(isInPictureInPictureMode)
        update()
    }
    private fun showMini(){
        if(!packageManager.hasSystemFeature(android.content.pm.PackageManager.FEATURE_PICTURE_IN_PICTURE)){
            toast("Picture-in-picture is unavailable on this device.")
            return
        }
        val params=PictureInPictureParams.Builder().setAspectRatio(android.util.Rational(1,1))
        if(Build.VERSION.SDK_INT>=31)params.setSeamlessResizeEnabled(false)
        val entered=try {enterPictureInPictureMode(params.build())}catch(e:RuntimeException){false}
        if(!entered) toast("Check Luna’s Picture-in-picture access in Android Settings.")
    }
    private fun setMiniLayout(active:Boolean){
        full.visibility=if(active)View.GONE else View.VISIBLE
        mini.visibility=if(active)View.VISIBLE else View.GONE
    }
    override fun onPictureInPictureModeChanged(active:Boolean,config:android.content.res.Configuration){
        super.onPictureInPictureModeChanged(active,config)
        setMiniLayout(active)
    }
    private fun submit(){
        val text=field.text.toString().trim()
        if(text.isEmpty())return
        if(Companion.paired)Companion.send(text) else Companion.pair(text)
        field.setText("")
    }
    private fun listen(){
        try{
            startActivityForResult(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL,RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_PROMPT,"Ask Luna"),7)
        }catch(e:ActivityNotFoundException){toast("Install an Android speech recognizer to use voice input.")}
    }
    override fun onActivityResult(request:Int,result:Int,data:Intent?){
        super.onActivityResult(request,result,data)
        if(request==7 && result==RESULT_OK){
            val text=data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()?:return
            field.setText(text);field.setSelection(text.length)
            toast("Check the transcript and tap Send.")
        }
    }
    private fun toast(s:String)=Toast.makeText(this,s,Toast.LENGTH_SHORT).show()
    private fun gallery(){
        val names=arrayOf("Listening","Thinking","Coding","Searching","Processing","Celebrating","Confused","Low battery","Music")
        AlertDialog.Builder(this).setTitle("Luna’s reactions").setItems(names){_,i->pet.preview(i)}.show()
    }
    private fun handoff(){
        AlertDialog.Builder(this).setTitle("Who should reply?").setItems(arrayOf("Luna","Ultron")){_,i->
            Companion.send(if(i==0)"let Luna take over" else "let Ultron take over")
        }.show()
    }
    private fun linkInfo(){
        val b=AlertDialog.Builder(this).setTitle("Link to Ultron")
            .setMessage("Keep Termux SSH and the PC link window open. Enter the code shown on the PC. Requests use Ultron’s current desktop permissions. Android speech input may use your configured provider.")
            .setPositiveButton("OK",null)
        if(Companion.paired)b.setNegativeButton("Forget link"){_,_->Companion.forget()}
        b.show()
    }
    private fun toggleOverlay(){
        val i=Intent(this,FloatingLuna::class.java)
        if(FloatingLuna.running)stopService(i)
        else if(!Settings.canDrawOverlays(this)){
            AlertDialog.Builder(this).setTitle("Float Luna over other apps")
                .setMessage("Android may show a list of apps. Find Luna, enable Display over other apps, then come back here. Luna will appear automatically. You can hide her anytime from this screen.")
                .setPositiveButton("Open settings"){_,_->
                    try {
                        waitingForOverlay=true
                        startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,Uri.parse("package:"+packageName)))
                    }catch(e:ActivityNotFoundException){
                        waitingForOverlay=false
                        toast("Open Settings → Apps → Special app access → Display over other apps.")
                    }
                }.setNegativeButton("Cancel",null).show()
        } else {
            if(Build.VERSION.SDK_INT>=33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)!=0)
                requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS),10)
            startForegroundService(i)
        }
        floatButton.postDelayed({update()},400)
    }
    override fun onSaveInstanceState(out:Bundle){
        out.putBoolean("waitingForOverlay",waitingForOverlay)
        super.onSaveInstanceState(out)
    }
    override fun onResume(){
        super.onResume()
        if(waitingForOverlay){
            waitingForOverlay=false
            if(Settings.canDrawOverlays(this)){
                if(!FloatingLuna.running)toggleOverlay()
            }else toast("Display over other apps is still off for Luna.")
        }
    }
    override fun onStart(){super.onStart();Companion.subscribe(update)}
    override fun onStop(){Companion.unsubscribe(update);super.onStop()}
}
