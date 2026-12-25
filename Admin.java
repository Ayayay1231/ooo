// 680610762 Nititorn Sansri

import java.time.LocalDate;

public class Admin extends User{

    public Admin(){
       super();
    }
    public Admin(String name,int year , int month,int day){
        super(name, year, month, day);

    }
    public String getInfo(){
        return super.getInfo() + "| User type: admin";
    }
    public String getInfo(boolean full){
       if(full){
           return   super.getInfo() + " " + LocalDate.now();
       }else {
           return "Name: " + this.name;
       }
    }
}
