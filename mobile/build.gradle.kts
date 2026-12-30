plugins { id("com.android.application") version "9.2.1" }
android {
    namespace = "dev.ultron.luna"
    compileSdk = 36
    defaultConfig {
        applicationId = "dev.ultron.luna"
        minSdk = 28
        targetSdk = 36
        versionCode = 5
        versionName = "1.2"
    }
    sourceSets["main"].assets.srcDir("art")
}
