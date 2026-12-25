// 680610762 Nititorn Sansri

import  java.time.LocalDate;


public class User
{
    protected String name ;
    protected LocalDate dob ;
    protected int currentYear = 2026 ;

    public User(){
        this.name = "Unknown";
        this.dob = LocalDate.now();
    }

    public User(String name,int year,int month , int day){
       this.setName(name);
       this.setDob(year, month, day);
    }

    public String getName() {
        return name;
    }

    public LocalDate getDob() {
        return dob;
    }

    public void setName(String name) {
        this.name = name;
    }

    public void setDob(int year,int month ,int day) {
        LocalDate inputDob = LocalDate.of(year,month,day);
       if(!inputDob.isAfter(LocalDate.now())){
           this.dob = inputDob;
       }
       else {
           this.dob = LocalDate.now();
       }

    }

    protected String getInfo(){
        return "Name: " + this.name + ", DOB: " + this.dob;

    }
}
