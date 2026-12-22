#define _GNU_SOURCE
/* Native push-to-talk client. No Python, shell evaluation, or Google credentials. */
#include <curl/curl.h>
#include <ctype.h>
#include <json-c/json.h>
#include <utf8proc.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <signal.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include "asr_provider.h"
#include "audio.h"
#include "events.h"
#include "http_post.h"
#include "pipeline.h"

#define TEXT_MAX 131072
#define RECORD_LIMIT_SECONDS 180
static char state_dir[PATH_MAX], runtime_dir[PATH_MAX], ipc_dir[PATH_MAX];
static atomic_int busy = 0, released = 0;
static atomic_int exiting = 0;
static pthread_t worker;
static int worker_joinable = 0;
static const char *sample_file = NULL;
static int last_success = 0;
static struct asr_config provider = {0};
/* Wall-clock start of the current recording, in ms; lets a HUD show elapsed time. */
static long long recording_since = 0;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}
static void path_join(char *out, size_t cap, const char *a, const char *b) {
    if (snprintf(out, cap, "%s/%s", a, b) >= (int)cap) { fprintf(stderr,"Path too long\n"); exit(1); }
}
static void init_paths(void) {
    const char *home = getenv("HOME"), *run = getenv("XDG_RUNTIME_DIR");
    if (!home) { fprintf(stderr,"HOME missing\n"); exit(1); }
    snprintf(state_dir,sizeof(state_dir),"%s/.local/state/ct2vk-dictate",home);
    if (run) snprintf(runtime_dir,sizeof(runtime_dir),"%s",run);
    else snprintf(runtime_dir,sizeof(runtime_dir),"/run/user/%u",getuid());
    const char *sig = getenv("HYPRLAND_INSTANCE_SIGNATURE");
    if (sig) { char base[PATH_MAX]; path_join(base,sizeof(base),runtime_dir,"hypr"); path_join(ipc_dir,sizeof(ipc_dir),base,sig); }
    mkdir(state_dir,0700);
}
static int unix_connect(const char *path) {
    int fd = socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
    struct sockaddr_un addr = {.sun_family=AF_UNIX};
    if (strlen(path)>=sizeof(addr.sun_path)) { close(fd); errno=ENAMETOOLONG; return -1; }
    strcpy(addr.sun_path,path);
    struct timeval tv={.tv_sec=3};
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
    if (connect(fd,(struct sockaddr*)&addr,sizeof(addr))) { close(fd); return -1; }
    return fd;
}
static int write_all(int fd, const void *buf, size_t len) {
    const char *p=buf;
    while (len) {
        ssize_t n=write(fd,p,len);
        if (n<0 && errno==EINTR) continue;
        if (n<=0) return -1;
        p+=n; len-=(size_t)n;
    }
    return 0;
}
/* posix_spawn would also work; forked children do only async-signal-safe operations. */
static int run_input(char *const args[], const char *input) {
    int pipes[2];
    if (pipe2(pipes,O_CLOEXEC)) return -1;
    pid_t pid=fork();
    if (pid==0) {
        dup2(pipes[0],STDIN_FILENO);
        close(pipes[0]);close(pipes[1]);
        execvp(args[0],args);
        _exit(127);
    }
    close(pipes[0]);
    if (pid<0) {close(pipes[1]);return -1;}
    if (input) (void)write_all(pipes[1],input,strlen(input));
    close(pipes[1]);
    int status=0;
    while(waitpid(pid,&status,0)<0 && errno==EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
static void notify(const char *title,const char *message) {
    char *args[]={"notify-send","-a","ct2vk-dictate","-h",
        "string:x-canonical-private-synchronous:ct2vk-dictate",(char*)title,(char*)message,NULL};
    (void)run_input(args,NULL);
}
/* The shell HUD is the status surface. Only when no HUD is listening do outcomes
   that need the user to act fall back to a desktop notification. */
static void notify_without_hud(const char *title,const char *message) {
    if(!ev_subscribers())notify(title,message);
}
static int save_text(const char *name,const char *text);
static int capture_output(char *const args[],char *buffer,size_t cap){
    int pipes[2];if(pipe2(pipes,O_CLOEXEC))return -1;
    pid_t pid=fork();
    if(pid==0){
        dup2(pipes[1],STDOUT_FILENO);close(pipes[0]);close(pipes[1]);
        int quiet=open("/dev/null",O_RDWR);
        if(quiet>=0){dup2(quiet,STDIN_FILENO);dup2(quiet,STDERR_FILENO);close(quiet);}
        execvp(args[0],args);_exit(127);
    }
    close(pipes[1]);if(pid<0){close(pipes[0]);return -1;}
    fcntl(pipes[0],F_SETFL,O_NONBLOCK);
    size_t used=0;int eof=0;double deadline=now()+.5;
    while(now()<deadline && used<cap-1){
        ssize_t n=read(pipes[0],buffer+used,cap-1-used);
        if(n>0){used+=(size_t)n;continue;}
        if(n==0){eof=1;break;}
        if(errno!=EAGAIN && errno!=EWOULDBLOCK && errno!=EINTR)break;
        struct pollfd p={.fd=pipes[0],.events=POLLIN};poll(&p,1,10);
    }
    close(pipes[0]);buffer[used]=0;
    if(!eof)kill(pid,SIGKILL);
    int status=0;while(waitpid(pid,&status,0)<0 && errno==EINTR){}
    return eof && WIFEXITED(status) && WEXITSTATUS(status)==0?0:-1;
}
static int clipboard(const char *text) {
    if(save_text("clipboard.txt",text))return -1;
    char *args[]={"systemctl","--user","restart","ct2vk-dictate-clipboard.service",NULL};
    if(run_input(args,NULL))return -1;
    /* Type=exec service startup can precede Wayland selection ownership.
       Never send paste until reading the clipboard yields this exact result. */
    char *actual=malloc(TEXT_MAX+1);if(!actual)return -1;
    double deadline=now()+2;
    char *read_args[]={"wl-paste","--no-newline","--type","text/plain;charset=utf-8",NULL};
    while(now()<deadline){
        if(!capture_output(read_args,actual,TEXT_MAX+1) && !strcmp(actual,text)){free(actual);return 0;}
        struct timespec delay={.tv_nsec=20000000};nanosleep(&delay,NULL);
    }
    free(actual);return -1;
}
static char *read_file(const char *path, size_t limit) {
    FILE *f=fopen(path,"rb");
    if(!f)return NULL;
    char *buf=calloc(1,limit+1);
    if(buf)buf[fread(buf,1,limit,f)]=0;
    fclose(f);return buf;
}
static int save_text(const char *name,const char *text) {
    char path[PATH_MAX];path_join(path,sizeof(path),state_dir,name);
    int fd=open(path,O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0600);
    if(fd<0)return -1;
    int result=write_all(fd,text,strlen(text));
    if(close(fd))result=-1;
    return result;
}
static int focused_window(char *address,size_t cap) {
    char path[PATH_MAX];path_join(path,sizeof(path),ipc_dir,".socket.sock");
    int fd=unix_connect(path);
    if(fd<0)return -1;
    const char *cmd="j/activewindow";
    if(write_all(fd,cmd,strlen(cmd))){close(fd);return -1;}
    char buf[32768];size_t used=0;
    while(used<sizeof(buf)-1){
        ssize_t n=read(fd,buf+used,sizeof(buf)-1-used);
        if(n<=0)break;
        used+=(size_t)n;
    }
    close(fd);buf[used]=0;
    struct json_object *o=json_tokener_parse(buf),*v=NULL;
    int result=-1;
    if(o&&json_object_object_get_ex(o,"address",&v)){
        snprintf(address,cap,"%s",json_object_get_string(v));result=0;
    }
    if(o)json_object_put(o);
    return result;
}
static size_t clean_text(char *dst,size_t cap,const char *src) {
    size_t p=0,i=0,len=strlen(src);
    while(i<len){
        utf8proc_int32_t cp;
        utf8proc_ssize_t step=utf8proc_iterate((const utf8proc_uint8_t*)src+i,(utf8proc_ssize_t)(len-i),&cp);
        if(step<=0){i++;continue;}
        if(cp=='\n'||cp=='\r'||cp=='\t'){
            if(p+1>=cap)break;
            dst[p++]=' ';
        }else if(utf8proc_category(cp)!=UTF8PROC_CATEGORY_CC && utf8proc_category(cp)!=UTF8PROC_CATEGORY_CS){
            if(p+(size_t)step>=cap)break;
            memcpy(dst+p,src+i,(size_t)step);p+=(size_t)step;
        }
        i+=(size_t)step;
    }
    dst[p]=0;
    return p;
}
static int paste_command(char *out,size_t cap,const char *target){
    if(strncmp(target,"0x",2) || !target[2] || strlen(target)>79)return -1;
    for(const char *p=target+2;*p;p++)if(!isxdigit((unsigned char)*p))return -1;
    /* Same tag-aware shortcut and down/up split as Omarchy clipboard.lua.
       Only a validated window address enters Lua; recognized text never does. */
    int n=snprintf(out,cap,
        "dispatch (function() "
        "local w=hl.get_active_window(); "
        "if not w or w.address~='%s' then error('ASR target focus changed') end; "
        "local mods='CTRL'; "
        "for _,tag in ipairs(w.tags or {}) do "
        "if tag:gsub('%%*$','')=='terminal' then mods='CTRL SHIFT' end end; "
        "hl.dispatch(hl.dsp.send_key_state({mods=mods,key='V',state='down'})); "
        "hl.timer(function() hl.dispatch(hl.dsp.send_key_state({mods=mods,key='V',state='up'})) end,"
        "{timeout=50,type='oneshot'}); "
        "return hl.dsp.no_op() end)()",target);
    return n>0 && (size_t)n<cap?0:-1;
}
static int paste_into(const char *target){
    char command[2048],path[PATH_MAX],reply[1024];
    if(paste_command(command,sizeof(command),target))return -1;
    path_join(path,sizeof(path),ipc_dir,".socket.sock");
    int fd=unix_connect(path);if(fd<0)return -1;
    if(write_all(fd,command,strlen(command))){close(fd);return -1;}
    size_t used=0;
    while(used<sizeof(reply)-1){
        ssize_t n=read(fd,reply+used,sizeof(reply)-1-used);
        if(n<=0)break;
        used+=(size_t)n;
    }
    close(fd);reply[used]=0;
    return !strncmp(reply,"ok",2)?0:-1;
}
static int capture_start(int *fd,pid_t *pid) {
    int p[2];if(pipe2(p,O_CLOEXEC))return -1;
    int err=open("/dev/null",O_WRONLY|O_CLOEXEC);
    *pid=fork();
    if(*pid==0){
        dup2(p[1],STDOUT_FILENO);
        if(err>=0)dup2(err,STDERR_FILENO);
        close(p[0]);close(p[1]);
        /* pw-record block-buffers stdout when it is a pipe, which delivers audio in
           128 ms lumps. Unbuffered output keeps the level meter live; stdbuf execs
           pw-record in place, so the recorder pid still receives our SIGINT. */
        const char *source=getenv("ASR_AUDIO_SOURCE");
        char *args[12];int n=0;
        args[n++]="stdbuf";args[n++]="-o0";args[n++]="pw-record";
        if(source){args[n++]="--target";args[n++]=(char*)source;}
        if(source&&getenv("ASR_CAPTURE_SINK"))args[n++]="--properties={ stream.capture.sink = true }";
        args[n++]="--rate=16000";args[n++]="--channels=1";args[n++]="--format=s16";args[n++]="--raw";args[n++]="-";
        args[n]=NULL;
        execvp(args[0],args);
        _exit(127);
    }
    close(p[1]);if(err>=0)close(err);
    if(*pid<0){close(p[0]);return -1;}
    *fd=p[0];fcntl(*fd,F_SETFL,O_NONBLOCK);return 0;
}
static void focus_events(int fd,const char *target,int *paused){
    if(fd<0)return;
    char events[8192];ssize_t n;
    while((n=read(fd,events,sizeof(events)-1))>0){
        events[n]=0;char *line=events;
        while(line && *line){
            char *next=strchr(line,'\n');if(next)*next++=0;
            if(!strncmp(line,"activewindowv2>>",16)){
                const char *address=line+16,*expected=target;
                if(!strncmp(address,"0x",2))address+=2;
                if(!strncmp(expected,"0x",2))expected+=2;
                if(strcmp(address,expected))*paused=1;
            }
            line=next;
        }
    }
}
static long long wall_ms(void) {
    struct timespec ts;clock_gettime(CLOCK_REALTIME,&ts);
    return ts.tv_sec*1000LL+ts.tv_nsec/1000000;
}
static void publish_recording(int paste) {
    ev_state(1,"{\"state\":\"recording\",\"since\":%lld,\"limit\":%d,\"paste\":%s}",
             recording_since,RECORD_LIMIT_SECONDS,paste?"true":"false");
}
static size_t utf8_characters(const char *s) {
    size_t n=0;
    for(;*s;s++)n+=((unsigned char)*s&0xC0)!=0x80;
    return n;
}
/* Feeds microphone PCM to disk, HUD meter, and optional local overlap pipeline. */
static int record_whole(int *mic,int audio,pid_t *recorder,int *stop_sent,off_t *written,
                        int event_fd,const char *target,int *paused,double started,
                        struct dictation_pipeline *pipe,
                        const char **code,char *error,size_t error_cap){
    int paste_announced=!*paused;
    while(!atomic_load(&exiting)){
        if((atomic_load(&released)||now()-started>=RECORD_LIMIT_SECONDS) && !*stop_sent){
            kill(*recorder,SIGINT);*stop_sent=1;
        }
        for(int k=0;k<32;k++){
            char block[8192];ssize_t n=read(*mic,block,sizeof(block));
            if(n>0){
                if(write_all(audio,block,(size_t)n)){*code="storage";snprintf(error,error_cap,"Cannot save recording");return -1;}
                *written+=n;
                ev_audio((const unsigned char*)block,(size_t)n);
                if(pipe)dictation_pipeline_feed(pipe,(const unsigned char*)block,(size_t)n);
            }else if(n==0){
                close(*mic);*mic=-1;
                int status=0;while(waitpid(*recorder,&status,0)<0 && errno==EINTR){}
                *recorder=-1;
                if(!*stop_sent){*code="microphone";snprintf(error,error_cap,"Microphone stopped before key release");return -1;}
                focus_events(event_fd,target,paused);
                return 0;
            }else if(errno==EAGAIN||errno==EWOULDBLOCK)break;
            else if(errno!=EINTR){*code="microphone";snprintf(error,error_cap,"Microphone read failed");return -1;}
        }
        focus_events(event_fd,target,paused);
        /* Tell the HUD as soon as the result can only be copied, not pasted. */
        if(*paused && paste_announced){publish_recording(0);paste_announced=0;}
        struct pollfd p[2]={{.fd=*mic,.events=POLLIN},{.fd=event_fd,.events=POLLIN}};
        poll(p,event_fd>=0?2:1,20);
    }
    *code="cancelled";snprintf(error,error_cap,"Recording cancelled; local audio preserved");return -1;
}
static void *dictate(void *unused) {
    (void)unused;
    int mic=-1,audio=-1,event_fd=-1,paused=0,final=0,pasted=0,copied=0;
    int stop_sent=0;pid_t recorder=-1;
    off_t written=0;double started=now();
    struct json_object *usage=NULL,*metrics=NULL;
    char target[80]="",text[TEXT_MAX]="",error[1024]="",audio_path[PATH_MAX]="",timestamp[80];
    /* Stable machine-readable failure class for the HUD; `error` is the log detail. */
    const char *code="";
    char *token=NULL;
    struct dictation_pipeline *pipe=NULL;
    if(!sample_file && focused_window(target,sizeof(target))){
        code="no-window";snprintf(error,sizeof(error),"No focused Hyprland window");goto cleanup;
    }
    if(!sample_file){
        char event_path[PATH_MAX];path_join(event_path,sizeof(event_path),ipc_dir,".socket2.sock");
        event_fd=unix_connect(event_path);
        if(event_fd>=0)fcntl(event_fd,F_SETFL,O_NONBLOCK);
        else paused=1; /* Without a focus subscription, copy only rather than risk a wrong target. */
    }
    time_t wall=time(NULL);struct tm tm;localtime_r(&wall,&tm);
    strftime(timestamp,sizeof(timestamp),"%Y%m%d-%H%M%S",&tm);
    if(sample_file){
        snprintf(audio_path,sizeof(audio_path),"%s",sample_file);
        audio=open(sample_file,O_RDONLY|O_CLOEXEC);
        struct stat st;
        if(audio<0 || fstat(audio,&st)){snprintf(error,sizeof(error),"Cannot open sample audio");goto cleanup;}
        written=st.st_size;
    }else{
        char dir[PATH_MAX];path_join(dir,sizeof(dir),state_dir,"recordings");mkdir(dir,0700);
        if(snprintf(audio_path,sizeof(audio_path),"%s/%s-%ld.pcm",dir,timestamp,(long)getpid())>=(int)sizeof(audio_path)){
            code="storage";snprintf(error,sizeof(error),"Audio path too long");goto cleanup;
        }
        audio=open(audio_path,O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0600);
        if(audio<0){code="storage";snprintf(error,sizeof(error),"Cannot create recording file");goto cleanup;}
        if(capture_start(&mic,&recorder)){code="microphone";snprintf(error,sizeof(error),"Cannot start microphone");goto cleanup;}
        if(provider.kind==ASR_PROVIDER_CT2VK && provider.overlap){
            pipe=dictation_pipeline_create(&provider);
        }
        recording_since=wall_ms();ev_audio_begin();publish_recording(!paused);
        if(record_whole(&mic,audio,&recorder,&stop_sent,&written,event_fd,target,&paused,started,pipe,&code,error,sizeof(error)))goto cleanup;
    }
    if(written<3200){
        final=1;
        if(sample_file)printf("final %.3f \n",now()-started);
        goto cleanup;
    }
    ev_state(1,"{\"state\":\"transcribing\",\"since\":%lld}",wall_ms());
    /* Cloud batch providers start strictly after release; local ct2vk overlap finalizes here. */
    if(provider.requires_key){
        token=read_file(provider.key_file,512);
        if(!token){code="credential";snprintf(error,sizeof(error),"ASR credential is not ready");goto cleanup;}
        token[strcspn(token,"\r\n")]=0;
    }
    struct json_object *response=pipe
        ? dictation_pipeline_finish(pipe,&code,error,sizeof(error))
        : asr_transcribe(&provider,audio,token,&code,error,sizeof(error));
    struct json_object *value=NULL;
    if(!response)goto cleanup;
    if(json_object_object_get_ex(response,"text",&value))clean_text(text,sizeof(text),json_object_get_string(value));
    if(json_object_object_get_ex(response,"usage",&value))usage=json_object_get(value);
    if(json_object_object_get_ex(response,"metrics",&value))metrics=json_object_get(value);
    json_object_put(response);final=1;
    if(sample_file){
        printf("final %.3f %s\n",now()-started,text);
    }else if(text[0]){
        /* Clipboard is both the insertion mechanism and the recovery backup. */
        if(save_text("last.txt",text) || clipboard(text)){
            code="clipboard";snprintf(error,sizeof(error),"Clipboard not ready; no paste sent, recording/result retained");
            goto cleanup;
        }
        copied=1;
        focus_events(event_fd,target,&paused);
        char current[80];
        if(!paused && (focused_window(current,sizeof(current)) || strcmp(current,target)))paused=1;
        if(!paused){
            if(paste_into(target)){
                paused=1;
                code="paste";snprintf(error,sizeof(error),"Automatic paste failed; full result is in the clipboard");
            }else pasted=1;
        }
    }
cleanup:
    if(pipe){dictation_pipeline_destroy(pipe);pipe=NULL;}
    if(recorder>0){kill(recorder,SIGINT);if(mic>=0)close(mic);mic=-1;waitpid(recorder,NULL,0);}
    if(mic>=0)close(mic);
    if(audio>=0)close(audio);
    if(event_fd>=0)close(event_fd);
    if(token){explicit_bzero(token,strlen(token));free(token);}
    struct json_object *out=json_object_new_object();
    json_object_object_add(out,"final",json_object_new_boolean(final));
    json_object_object_add(out,"text",json_object_new_string(text));
    json_object_object_add(out,"error",json_object_new_string(error));
    json_object_object_add(out,"audio",json_object_new_string(audio_path));
    json_object_object_add(out,"paused",json_object_new_boolean(paused));
    json_object_object_add(out,"pasted",json_object_new_boolean(pasted));
    json_object_object_add(out,"clipboard_ready",json_object_new_boolean(copied));
    json_object_object_add(out,"input_method",json_object_new_string("clipboard-paste"));
    json_object_object_add(out,"provider",json_object_new_string(provider.provider));
    json_object_object_add(out,"model",json_object_new_string(provider.model));
    if(provider.resource_id[0])
        json_object_object_add(out,"resource_id",json_object_new_string(provider.resource_id));
    if(usage){
        json_object_object_add(out,"usage",usage);
        if(sample_file)printf("usage %s\n",json_object_to_json_string_ext(usage,JSON_C_TO_STRING_PLAIN));
    }
    if(metrics){
        json_object_object_add(out,"metrics",metrics);
        if(sample_file)printf("metrics %s\n",json_object_to_json_string_ext(metrics,JSON_C_TO_STRING_PLAIN));
    }
    if(!sample_file)save_text("last-result.json",json_object_to_json_string_ext(out,JSON_C_TO_STRING_PRETTY));
    json_object_put(out);
    if(atomic_load(&exiting))ev_state(0,"{\"state\":\"idle\"}");
    else if(error[0])ev_state(0,"{\"state\":\"error\",\"code\":\"%s\",\"kept\":\"%s\"}",code,
                              copied?"clipboard":text[0]?"text":written>0?"recording":"none");
    else if(text[0])ev_state(0,"{\"state\":\"done\",\"outcome\":\"%s\",\"chars\":%zu}",
                             pasted?"pasted":"copied",utf8_characters(text));
    else ev_state(0,"{\"state\":\"done\",\"outcome\":\"%s\"}",written<3200?"ignored":"empty");
    if(error[0]){
        fprintf(stderr,"ASR: %s\n",error);
        if(!sample_file)notify_without_hud("ASR：未能完成",copied?"全文已复制，请手动粘贴。":"录音已保留，可稍后重试。");
    }else if(!sample_file && text[0] && !pasted){
        notify_without_hud("ASR：完成","焦点已改变，全文已复制，请手动粘贴。");
    }
    last_success=final&&!error[0];
    atomic_store(&busy,0);
    return NULL;
}
static int request(const char *socket_name,const char *message) {
    char path[PATH_MAX];path_join(path,sizeof(path),runtime_dir,socket_name);
    int fd=unix_connect(path);
    if(fd<0){
        perror("ASR control service");
        /* The daemon drives the HUD, so a dead daemon has no other way to say so. */
        if(!strcmp(message,"start"))notify("ASR：服务未运行","systemctl --user start ct2vk-dictate-client.service");
        return 1;
    }
    if(write_all(fd,message,strlen(message))){close(fd);return 1;}
    struct timeval tv={.tv_sec=120};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
    char buf[32768];ssize_t n=read(fd,buf,sizeof(buf)-1);close(fd);
    if(n<=0)return 1;
    buf[n]=0;printf("%s",buf);
    return strstr(buf,"\"ok\": false")||strstr(buf,"\"ok\":false")?1:0;
}
static void handle_signal(int sig){(void)sig;atomic_store(&released,1);atomic_store(&exiting,1);}
static int daemon_main(void) {
    char path[PATH_MAX];path_join(path,sizeof(path),runtime_dir,"ct2vk-dictate.sock");
    int server=socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
    struct sockaddr_un addr={.sun_family=AF_UNIX};
    if(strlen(path)>=sizeof(addr.sun_path))return 1;
    strcpy(addr.sun_path,path);unlink(path);
    if(bind(server,(struct sockaddr*)&addr,sizeof(addr))||listen(server,4)){perror("ASR daemon socket");close(server);return 1;}
    chmod(path,0600);signal(SIGTERM,handle_signal);signal(SIGINT,handle_signal);
    while(!atomic_load(&exiting)){
        struct pollfd p={.fd=server,.events=POLLIN};
        if(poll(&p,1,200)<=0)continue;
        int fd=accept4(server,NULL,NULL,SOCK_CLOEXEC);if(fd<0)continue;
        struct ucred peer;socklen_t plen=sizeof(peer);
        if(getsockopt(fd,SOL_SOCKET,SO_PEERCRED,&peer,&plen)||peer.uid!=getuid()){close(fd);continue;}
        struct timeval tv={.tv_sec=2};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv));
        char cmd[64];ssize_t n=read(fd,cmd,sizeof(cmd)-1);if(n<=0){close(fd);continue;}cmd[n]=0;
        /* A HUD keeps this connection open and receives the status stream on it. */
        if(!strncmp(cmd,"subscribe",9)){ev_subscribe(fd);continue;}
        const char *reply="{\"ok\":true}\n";
        if(!strncmp(cmd,"start",5)){
            if(atomic_load(&busy))reply="{\"ok\":false,\"error\":\"ASR is still recording or finishing\"}\n";
            else{
                if(worker_joinable)pthread_join(worker,NULL);
                atomic_store(&released,0);atomic_store(&busy,1);
                if(pthread_create(&worker,NULL,dictate,NULL)){atomic_store(&busy,0);reply="{\"ok\":false,\"error\":\"Cannot start recording worker\"}\n";}
                else worker_joinable=1;
            }
        }else if(!strncmp(cmd,"stop",4))atomic_store(&released,1);
        else if(!strncmp(cmd,"status",6))reply=atomic_load(&busy)?"{\"busy\":true}\n":"{\"busy\":false}\n";
        else reply="{\"ok\":false,\"error\":\"Unknown action\"}\n";
        (void)write_all(fd,reply,strlen(reply));close(fd);
    }
    if(worker_joinable)pthread_join(worker,NULL);
    close(server);unlink(path);return 0;
}
static int self_test(void) {
    char clean[256],command[2048];
    const char *mixed="中文 mise / Python，MES stays English.";
    clean_text(clean,sizeof(clean),mixed);if(strcmp(clean,mixed))return 1;
    clean_text(clean,sizeof(clean),"a\nb\033[31m");if(strcmp(clean,"a b[31m"))return 1;
    if(paste_command(command,sizeof(command),"0xfeed"))return 1;
    if(!strstr(command,"send_key_state") || !strstr(command,"CTRL SHIFT") ||
       !strstr(command,"state='up'") || !strstr(command,"terminal"))return 1;
    if(!paste_command(command,sizeof(command),"0xfeed'; error('injected')"))return 1;
    puts("API dictation tests passed: mixed text preserved, guarded clipboard paste, no text keystrokes");
    return asr_provider_self_test() || asr_audio_self_test() || http_post_self_test() ||
           ev_self_test() || dictation_pipeline_self_test();
}
static int run_test_overlap(const char *path) {
    if(provider.kind!=ASR_PROVIDER_CT2VK){
        fprintf(stderr,"test-overlap requires ct2vk provider\n");return 1;
    }
    int fd=open(path,O_RDONLY|O_CLOEXEC);
    if(fd<0){perror("open");return 1;}
    struct dictation_pipeline *pipe=dictation_pipeline_create(&provider);
    if(!pipe){close(fd);fprintf(stderr,"Cannot create overlap pipeline\n");return 1;}
    unsigned char frame[640]; /* 20 ms at 16 kHz mono PCM16LE */
    ssize_t n;
    while((n=read(fd,frame,sizeof(frame)))>0){
        dictation_pipeline_feed(pipe,frame,(size_t)n);
        struct timespec ts={.tv_sec=0,.tv_nsec=20000000L};
        nanosleep(&ts,NULL);
    }
    close(fd);
    const char *code="";char error[512]="";
    struct json_object *res=dictation_pipeline_finish(pipe,&code,error,sizeof(error));
    dictation_pipeline_destroy(pipe);
    if(!res){fprintf(stderr,"overlap failed (%s): %s\n",code,error);return 1;}
    puts(json_object_to_json_string_ext(res,JSON_C_TO_STRING_PRETTY));
    json_object_put(res);
    return 0;
}
int main(int argc,char **argv) {
    umask(0077);signal(SIGPIPE,SIG_IGN);init_paths();
    const char *cmd=argc>1?argv[1]:"status";int result=0;
    char provider_path[PATH_MAX];path_join(provider_path,sizeof(provider_path),state_dir,"provider.json");
    if(strcmp(cmd,"self-test") && asr_load_config(provider_path,&provider)!=1){
        fprintf(stderr,"Missing/invalid official HTTP ASR configuration; no fallback is enabled\n");return 1;
    }
    curl_global_init(CURL_GLOBAL_DEFAULT);
    if(!strcmp(cmd,"daemon"))result=daemon_main();
    else if(!strcmp(cmd,"self-test"))result=self_test();
    else if(!strcmp(cmd,"start")||!strcmp(cmd,"stop"))result=request("ct2vk-dictate.sock",cmd);
    else if(!strcmp(cmd,"status")){
        result=request("ct2vk-dictate.sock","status");
        {
            struct json_object *o=json_object_new_object();
            json_object_object_add(o,"provider",json_object_new_string(provider.provider));
            json_object_object_add(o,"model",json_object_new_string(provider.model));
            if(provider.resource_id[0])
                json_object_object_add(o,"resource_id",json_object_new_string(provider.resource_id));
            json_object_object_add(o,"mode",json_object_new_string(
                (provider.kind==ASR_PROVIDER_CT2VK && provider.overlap)?"in-speech-overlap":"release-upload"));
            json_object_object_add(o,"insertion",json_object_new_string("clipboard-paste"));
            json_object_object_add(o,"codec",json_object_new_string(
                provider.kind==ASR_PROVIDER_CT2VK?"pcm16le-16k-uds":"opus-24k-vbr-ogg"));
            json_object_object_add(o,"host",json_object_new_string(provider.host));
            if(provider.socket_path[0])
                json_object_object_add(o,"socket",json_object_new_string(provider.socket_path));
            if(provider.postprocess.enabled)
                json_object_object_add(o,"postprocess_model",json_object_new_string(provider.postprocess.model));
            json_object_object_add(o,"credential_present",json_object_new_boolean(
                provider.requires_key?(access(provider.key_file,R_OK)==0):1));
            json_object_object_add(o,"dedicated_gpu",json_object_new_boolean(0));
            puts(json_object_to_json_string_ext(o,JSON_C_TO_STRING_PRETTY));json_object_put(o);
        }
    }else if(!strcmp(cmd,"warm")){
        struct json_object *o=json_object_new_object();
        json_object_object_add(o,"provider",json_object_new_string(provider.provider));
        json_object_object_add(o,"warmup_required",json_object_new_boolean(0));
        puts(json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN));json_object_put(o);
    }else if(!strcmp(cmd,"shutdown")){
        struct json_object *o=json_object_new_object();
        json_object_object_add(o,"provider",json_object_new_string(provider.provider));
        json_object_object_add(o,"dedicated_gpu",json_object_new_boolean(0));
        puts(json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN));json_object_put(o);
    }
    else if(!strcmp(cmd,"copy")){
        char path[PATH_MAX];path_join(path,sizeof(path),state_dir,"last.txt");
        char *text=read_file(path,TEXT_MAX);
        if(text){result=clipboard(text);free(text);}else result=1;
    }else if(!strcmp(cmd,"test-file")&&argc==3){
        sample_file=argv[2];atomic_store(&busy,1);
        dictate(NULL);result=last_success?0:1;
    }else if(!strcmp(cmd,"test-overlap")&&argc==3){
        result=run_test_overlap(argv[2]);
    }else{fprintf(stderr,"Usage: ct2vk-dictate {start|stop|status|warm|shutdown|copy|daemon|self-test|test-file FILE.pcm|test-overlap FILE.pcm}\n");result=1;}
    http_post_cleanup();curl_global_cleanup();return result;
}
