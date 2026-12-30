package dev.ultron.luna

import android.app.*
import android.content.Intent
import android.graphics.PixelFormat
import android.os.IBinder
import android.provider.Settings
import android.view.*

class FloatingLuna:Service(){
    companion object { var running=false }
    private lateinit var pet:LunaView
    private lateinit var wm:WindowManager
    private val watch:()->Unit={pet.invalidate()}
    override fun onBind(i:Intent):IBinder?=null
    override fun onStartCommand(intent:Intent?,flags:Int,startId:Int):Int{
        if(intent?.action=="hide" || !Settings.canDrawOverlays(this)){
            stopSelf();return START_NOT_STICKY
        }
        if(running)return START_NOT_STICKY
        dev.ultron.luna.Companion.init(this)
        val nm=getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("pet","Floating Luna",NotificationManager.IMPORTANCE_LOW))
        val open=Intent(this,MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        val close=PendingIntent.getService(this,1,Intent(this,FloatingLuna::class.java).setAction("hide"),PendingIntent.FLAG_IMMUTABLE)
        startForeground(18,Notification.Builder(this,"pet").setSmallIcon(android.R.drawable.star_on)
            .setContentTitle("Luna is on your desktop").setContentText("Tap to chat or drag Luna to move.")
            .setContentIntent(PendingIntent.getActivity(this,0,open,PendingIntent.FLAG_IMMUTABLE))
            .addAction(Notification.Action.Builder(null,"Hide",close).build()).setOngoing(true).build())
        wm=getSystemService(WindowManager::class.java)
        val lp=WindowManager.LayoutParams(dp(114),dp(114),WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,PixelFormat.TRANSLUCENT)
        lp.gravity=Gravity.TOP or Gravity.LEFT
        lp.x=dp(18);lp.y=dp(160)
        var x=0;var y=0
        pet=LunaView(this).apply{
            this.open={startActivity(open)}
            setOnTouchListener{_,event->
                if(event.actionMasked==MotionEvent.ACTION_DOWN){x=lp.x;y=lp.y}
                false
            }
            moveBy={dx,dy->
                lp.x=(x+dx).coerceIn(0,(resources.displayMetrics.widthPixels-lp.width).coerceAtLeast(0))
                lp.y=(y+dy).coerceIn(0,(resources.displayMetrics.heightPixels-lp.height).coerceAtLeast(0))
                wm.updateViewLayout(this,lp)
            }
        }
        try {wm.addView(pet,lp)}catch(e:RuntimeException){
            android.widget.Toast.makeText(this,"Android blocked Luna’s floating window. Check Display over other apps.",android.widget.Toast.LENGTH_LONG).show()
            stopSelf()
            return START_NOT_STICKY
        }
        running=true
        dev.ultron.luna.Companion.subscribe(watch)
        return START_NOT_STICKY
    }
    override fun onDestroy(){
        if(running){
            dev.ultron.luna.Companion.unsubscribe(watch)
            wm.removeView(pet)
        }
        running=false
        super.onDestroy()
    }
}
